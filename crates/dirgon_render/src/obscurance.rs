//! Contact shading between geometry and other surfaces, including animated
//! meshes. Kept independent of post processing and the first-person layer.
use super::{Camera,HDR_FORMAT};
use wgpu::*;

pub(super) struct Obscurance {
    gather: RenderPipeline,
    apply: RenderPipeline,
    params: Buffer,
}
pub(super) struct Surfaces {
    raw: TextureView,
    read_depth: BindGroup,
    read_raw: BindGroup,
}
impl Obscurance {
    pub fn new(device:&Device,msaa:u32)->Self{
        let wgsl=include_str!("shaders/obscurance.wgsl");
        let source=if msaa>1{wgsl.into()}else{
            wgsl.replace("texture_depth_multisampled_2d","texture_depth_2d").into()
        };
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
        let multiply=BlendState{
            color:BlendComponent{
                src_factor:BlendFactor::Dst,dst_factor:BlendFactor::Zero,operation:BlendOperation::Add
            },
            alpha:BlendComponent{src_factor:BlendFactor::Zero,dst_factor:BlendFactor::One,operation:BlendOperation::Add},
        };
        Self{
            gather:pipeline("gather",TextureFormat::Rg16Float,None,1),
            apply:pipeline("apply",HDR_FORMAT,Some(multiply),msaa),
            params:device.create_buffer(&BufferDescriptor{
                label:Some("obscurance params"),size:16,usage:BufferUsages::UNIFORM|BufferUsages::COPY_DST,
                mapped_at_creation:false,
            }),
        }
    }

    pub fn surfaces(&self,device:&Device,depth:&TextureView,w:u32,h:u32)->Surfaces{
        let raw=device.create_texture(&TextureDescriptor{
            label:Some("ambient obscurance and depth"),
            size:Extent3d{width:w.div_ceil(2),height:h.div_ceil(2),depth_or_array_layers:1},
            mip_level_count:1,sample_count:1,dimension:TextureDimension::D2,format:TextureFormat::Rg16Float,
            usage:TextureUsages::TEXTURE_BINDING|TextureUsages::RENDER_ATTACHMENT,view_formats:&[],
        }).create_view(&Default::default());
        let make=|pipe:&RenderPipeline,extra:bool|{
            let entries=[
                BindGroupEntry{binding:0,resource:BindingResource::TextureView(depth)},
                BindGroupEntry{binding:1,resource:self.params.as_entire_binding()},
                BindGroupEntry{binding:2,resource:BindingResource::TextureView(&raw)},
            ];
            device.create_bind_group(&BindGroupDescriptor{
                label:Some("ambient obscurance"),layout:&pipe.get_bind_group_layout(0),
                entries:&entries[..if extra{3}else{2}],
            })
        };
        let read_depth=make(&self.gather,false);
        let read_raw=make(&self.apply,true);
        Surfaces{raw,read_depth,read_raw}
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(&self,encoder:&mut CommandEncoder,queue:&Queue,s:&Surfaces,cam:&Camera,aspect:f32,
        strength:f32,target:&TextureView,resolve:Option<&TextureView>){
        let t=(cam.fov_y*0.5).tan();
        queue.write_buffer(&self.params,0,bytemuck::cast_slice(&[t*aspect,t,cam.near,strength]));
        for (pipeline,bind,view,resolve_target,load) in [
            (&self.gather,&s.read_depth,&s.raw,None,LoadOp::Clear(Color::BLACK)),
            (&self.apply,&s.read_raw,target,resolve,LoadOp::Load),
        ]{
            let mut pass=encoder.begin_render_pass(&RenderPassDescriptor{
                label:Some("ambient obscurance"),
                color_attachments:&[Some(RenderPassColorAttachment{
                    view,resolve_target,depth_slice:None,
                    ops:Operations{load,store:if resolve_target.is_some(){StoreOp::Discard}else{StoreOp::Store}},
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
