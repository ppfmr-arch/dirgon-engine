//! Contact shading between geometry and other surfaces, including animated
//! meshes. Kept independent of post processing and the first-person layer.
use super::{Camera,HDR_FORMAT};
use wgpu::*;

pub(super) struct Obscurance {
    gather: RenderPipeline,
    apply: RenderPipeline,
    overlay: Option<RenderPipeline>,
    params: Buffer,
}
pub(super) struct Surfaces {
    raw: TextureView,
    read_depth: BindGroup,
    read_raw: BindGroup,
    read_overlay: Option<BindGroup>,
}
impl Obscurance {
    pub fn new(device:&Device,msaa:u32)->Self{
        let source=crate::shaders::obscurance(msaa);
        let module=device.create_shader_module(ShaderModuleDescriptor{
            label:Some("ambient obscurance"),source:ShaderSource::Wgsl(source),
        });
        let pipeline=|entry:&str,format:TextureFormat,blend:Option<BlendState>,count:u32|{
            device.create_render_pipeline(&RenderPipelineDescriptor{
                label:Some(entry),layout:None,vertex:VertexState{
                    module:&module,entry_point:Some("vs_main"),
                    compilation_options:Default::default(),buffers:&[],
                },
                primitive:Default::default(),depth_stencil:None,
                multisample:MultisampleState{count,..Default::default()},
                fragment:Some(FragmentState{
                    module:&module,entry_point:Some(entry),compilation_options:Default::default(),
                    targets:&[Some(ColorTargetState{format,blend,write_mask:ColorWrites::ALL})],
                }),
                multiview_mask:None,cache:None,
            })
        };
        let compose=BlendState{
            color:BlendComponent{
                src_factor:BlendFactor::One,dst_factor:BlendFactor::OneMinusSrcAlpha,operation:BlendOperation::Add
            },
            alpha:BlendComponent{src_factor:BlendFactor::Zero,dst_factor:BlendFactor::One,operation:BlendOperation::Add},
        };
        Self{
            gather:pipeline("gather",TextureFormat::Rgba16Float,None,1),
            apply:pipeline("apply",HDR_FORMAT,Some(compose),1),
            overlay:(msaa > 1).then(|| pipeline("apply",HDR_FORMAT,Some(compose),msaa)),
            params:device.create_buffer(&BufferDescriptor{
                label:Some("obscurance params"),size:16,usage:BufferUsages::UNIFORM|BufferUsages::COPY_DST,
                mapped_at_creation:false,
            }),
        }
    }

    pub fn surfaces(&self,device:&Device,depth:&TextureView,frame:&Buffer,
        shadows:&TextureView,sampler:&Sampler)->Surfaces{
        let (w,h)=(depth.texture().width(),depth.texture().height());
        let raw=device.create_texture(&TextureDescriptor{
            label:Some("ambient obscurance and depth"),
            size:Extent3d{width:w.div_ceil(2),height:h.div_ceil(2),depth_or_array_layers:1},
            mip_level_count:1,sample_count:1,dimension:TextureDimension::D2,format:TextureFormat::Rgba16Float,
            usage:TextureUsages::TEXTURE_BINDING|TextureUsages::RENDER_ATTACHMENT,view_formats:&[],
        }).create_view(&Default::default());
        let make=|pipe:&RenderPipeline,extra:bool|{
            let mut entries=vec![
                BindGroupEntry{binding:0,resource:frame.as_entire_binding()},
                BindGroupEntry{binding:7,resource:BindingResource::TextureView(depth)},
                BindGroupEntry{binding:8,resource:self.params.as_entire_binding()},
            ];
            if extra {
                entries.push(BindGroupEntry{binding:9,resource:BindingResource::TextureView(&raw)});
            } else {
                entries.push(BindGroupEntry{binding:1,resource:BindingResource::TextureView(shadows)});
                entries.push(BindGroupEntry{binding:2,resource:BindingResource::Sampler(sampler)});
            }
            device.create_bind_group(&BindGroupDescriptor{
                label:Some("ambient obscurance"),layout:&pipe.get_bind_group_layout(0),
                entries:&entries,
            })
        };
        let read_depth=make(&self.gather,false);
        let read_raw=make(&self.apply,true);
        let read_overlay=self.overlay.as_ref().map(|pipe|make(pipe,true));
        Surfaces{raw,read_depth,read_raw,read_overlay}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(&self,encoder:&mut CommandEncoder,queue:&Queue,s:&Surfaces,cam:&Camera,aspect:f32,
        strength:f32,target:&TextureView){
        let t=(cam.fov_y*0.5).tan();
        queue.write_buffer(&self.params,0,bytemuck::cast_slice(&[t*aspect,t,cam.near,strength]));
        let (apply,raw)=if target.texture().sample_count()>1 {
            (self.overlay.as_ref().unwrap(),s.read_overlay.as_ref().unwrap())
        } else { (&self.apply,&s.read_raw) };
        for (pipeline,bind,view,load) in [
            (&self.gather,&s.read_depth,&s.raw,LoadOp::Clear(Color::BLACK)),
            (apply,raw,target,LoadOp::Load),
        ]{
            let mut pass=encoder.begin_render_pass(&RenderPassDescriptor{
                label:Some("ambient obscurance"),
                color_attachments:&[Some(RenderPassColorAttachment{
                    view,resolve_target:None,depth_slice:None,
                    ops:Operations{load,store:StoreOp::Store},
                })],
                depth_stencil_attachment:None,
                timestamp_writes:None,occlusion_query_set:None,multiview_mask:None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0,bind,&[]);
            pass.draw(0..3,0..1);
        }
    }
}
