//! Dirgon networking: a small connection-oriented layer over UDP for client/server games.
//!
//! * One [`Host`] is either a server (accepts peers) or a client (one connection to a server).
//! * Two channels: [`Channel::Reliable`] (ordered, acknowledged, resent, large messages are
//!   fragmented) and [`Channel::Unreliable`] (latest-state snapshots; may drop or reorder).
//! * Handshake with a per-connection session token, keep-alives, timeouts and graceful
//!   disconnect. Everything is non-blocking: call [`Host::poll`] once per frame; it receives,
//!   runs timers, flushes queued messages and returns events.
//!
//! Peer ids: the server is always [`SERVER_PEER`] (1); clients get ids from 2 upwards.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};
use std::time::{Duration, Instant};

pub type PeerId = u32;
/// The server's peer id as seen by clients (and its own `local_id`).
pub const SERVER_PEER: PeerId = 1;

const MAX_DATAGRAM: usize = 1200;
const HEADER: usize = 4 + 1 + 8 + 2 + 4; // protocol, kind, token, ack, ack bits
const MSG_HEADER: usize = 1 + 2 + 2 + 2; // flags, seq, len, fragment index/count
/// Largest payload of a single unreliable message.
pub const MAX_UNRELIABLE: usize = MAX_DATAGRAM - HEADER - MSG_HEADER;
const FRAGMENT: usize = MAX_UNRELIABLE;
const MAX_FRAGMENTS: usize = 255;
/// Largest reliable message (fragmented on the wire).
pub const MAX_RELIABLE: usize = FRAGMENT * MAX_FRAGMENTS;
const SEND_WINDOW: u16 = 512;

const K_CONNECT: u8 = 1;
const K_ACCEPT: u8 = 2;
const K_DENY: u8 = 3;
const K_DISCONNECT: u8 = 4;
const K_DATA: u8 = 5;

const F_RELIABLE: u8 = 1;
const F_FRAGMENT: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Reliable,
    Unreliable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisconnectReason {
    /// Nothing heard from the peer within the timeout (also: connect attempt unanswered).
    Timeout,
    /// The peer closed the connection.
    Closed,
    /// The server refused the connection (full, not accepting, wrong protocol).
    Refused,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetEvent {
    Connected(PeerId),
    Disconnected(PeerId, DisconnectReason),
    Message { peer: PeerId, channel: Channel, data: Vec<u8> },
}

#[derive(Clone, Debug)]
pub struct NetConfig {
    /// Packets from other games / protocol versions are ignored or refused.
    pub protocol_id: u32,
    /// Server: maximum number of connected clients.
    pub max_peers: usize,
    pub timeout: Duration,
    pub keepalive: Duration,
    /// Testing aid: fraction of outgoing datagrams silently dropped (0 = none).
    pub simulated_loss: f32,
}

impl Default for NetConfig {
    fn default() -> Self {
        Self { protocol_id: 0x4447_4e31, max_peers: 16, timeout: Duration::from_secs(10), keepalive: Duration::from_millis(250), simulated_loss: 0.0 }
    }
}

fn random_u64() -> u64 {
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    h.finish()
}

fn seq_le(a: u16, b: u16) -> bool {
    (b.wrapping_sub(a) as i16) >= 0
}

struct Pending {
    seq: u16,
    flags: u8,
    frag: (u8, u8),
    data: Vec<u8>,
    sent: Option<Instant>,
    first_sent: Option<Instant>,
    resent: bool,
}

/// Out-of-order reliable message waiting for its predecessors: (flags, fragment, payload).
type Buffered = (u8, (u8, u8), Vec<u8>);

struct Peer {
    addr: SocketAddr,
    token: u64,
    last_recv: Instant,
    last_send: Instant,
    rtt: Option<f32>,
    out_seq: u16,
    out: VecDeque<Pending>,
    unreliable: Vec<Vec<u8>>,
    in_next: u16,
    in_buf: HashMap<u16, Buffered>,
    assembling: Vec<u8>,
    fragments: u8,
    ack_pending: bool,
}

impl Peer {
    fn new(addr: SocketAddr, token: u64, now: Instant) -> Self {
        Self {
            addr,
            token,
            last_recv: now,
            last_send: now,
            rtt: None,
            out_seq: 0,
            out: VecDeque::new(),
            unreliable: Vec::new(),
            in_next: 0,
            in_buf: HashMap::new(),
            assembling: Vec::new(),
            fragments: 0,
            ack_pending: false,
        }
    }

    fn ack_fields(&self) -> (u16, u32) {
        let mut bits = 0u32;
        for i in 0..32u16 {
            if self.in_buf.contains_key(&self.in_next.wrapping_add(1 + i)) {
                bits |= 1 << i;
            }
        }
        (self.in_next.wrapping_sub(1), bits)
    }

    fn on_ack(&mut self, cum: u16, bits: u32, now: Instant) {
        let mut sample = None;
        self.out.retain(|p| {
            let off = p.seq.wrapping_sub(cum.wrapping_add(2));
            let acked = seq_le(p.seq, cum) || (off < 32 && bits & (1 << off) != 0);
            if acked && !p.resent
                && let Some(t) = p.first_sent {
                    sample = Some(now.duration_since(t).as_secs_f32());
                }
            !acked
        });
        if let Some(s) = sample {
            self.rtt = Some(self.rtt.map_or(s, |old| old + (s - old) * 0.125));
        }
    }

    /// Deliver an incoming reliable message; returns completed messages in order.
    fn on_reliable(&mut self, seq: u16, flags: u8, frag: (u8, u8), data: Vec<u8>, out: &mut Vec<Vec<u8>>) {
        self.ack_pending = true;
        let diff = seq.wrapping_sub(self.in_next) as i16;
        if diff < 0 || diff >= SEND_WINDOW as i16 * 2 {
            return; // duplicate or nonsense
        }
        self.in_buf.insert(seq, (flags, frag, data));
        while let Some((flags, frag, data)) = self.in_buf.remove(&self.in_next) {
            self.in_next = self.in_next.wrapping_add(1);
            if flags & F_FRAGMENT != 0 {
                if frag.0 == 0 {
                    self.assembling.clear();
                    self.fragments = frag.1;
                }
                if frag.0 >= frag.1 || frag.1 != self.fragments
                    || self.assembling.len() != frag.0 as usize * FRAGMENT
                    || (frag.0 + 1 != frag.1 && data.len() != FRAGMENT)
                    || data.len() > FRAGMENT
                {
                    self.assembling.clear();
                    self.fragments = 0;
                    continue;
                }
                self.assembling.extend_from_slice(&data);
                if frag.0 + 1 == frag.1 {
                    out.push(std::mem::take(&mut self.assembling));
                }
            } else {
                self.assembling.clear();
                self.fragments = 0;
                out.push(data);
            }
        }
    }
}

enum Role {
    Server { accepting: bool, next_id: PeerId },
    Client { server: SocketAddr, salt: u64, state: ClientState, started: Instant, last_try: Option<Instant>, id: PeerId },
}

#[derive(PartialEq, Eq)]
enum ClientState {
    Connecting,
    Connected,
    Closed,
}

/// Bounded datagrams between a client and a gateway worker. As with UDP,
/// overflow drops a packet instead of blocking the game or network thread.
pub struct Relay {
    tx: std::sync::mpsc::SyncSender<Vec<u8>>,
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
}

impl Relay {
    pub fn pair() -> (Self, Self) {
        let (a, b) = std::sync::mpsc::sync_channel(256);
        let (c, d) = std::sync::mpsc::sync_channel(256);
        (Self { tx: a, rx: d }, Self { tx: c, rx: b })
    }

    pub fn send(&self, data: &[u8]) {
        if (13..=MAX_DATAGRAM).contains(&data.len()) {
            let _ = self.tx.try_send(data.to_vec());
        }
    }

    pub fn receive(&self) -> Option<Vec<u8>> {
        self.rx.try_recv().ok()
    }
}

enum Transport {
    Udp(UdpSocket),
    Relay(Relay),
}

// Only an internal key for the peer table. No socket is opened for a relay.
const RELAY_PEER: SocketAddr = SocketAddr::V4(std::net::SocketAddrV4::new(std::net::Ipv4Addr::UNSPECIFIED, 0));

/// A server or client endpoint.
pub struct Host {
    socket: Transport,
    cfg: NetConfig,
    role: Role,
    peers: HashMap<PeerId, Peer>,
    by_addr: HashMap<SocketAddr, PeerId>,
    events: Vec<NetEvent>,
    loss_state: u64,
    buf: Vec<u8>,
}

impl Host {
    /// Listen on `port` (all interfaces, IPv4). Port 0 picks a free one (see [`Host::local_addr`]).
    pub fn server(port: u16, cfg: NetConfig) -> io::Result<Self> {
        Self::server_on(([0, 0, 0, 0], port).into(), cfg)
    }

    /// Listen on a specific interface (e.g. loopback behind a gateway).
    pub fn server_on(addr: SocketAddr, cfg: NetConfig) -> io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        Self::with_socket(socket, cfg, Role::Server { accepting: true, next_id: 2 })
    }

    /// Start connecting to `addr` ("host:port"); a [`NetEvent::Connected`] for
    /// [`SERVER_PEER`] arrives once the server accepts.
    pub fn client(addr: &str, cfg: NetConfig) -> io::Result<Self> {
        let server = addr
            .to_socket_addrs()?
            .find(|a| a.is_ipv4())
            .or_else(|| addr.to_socket_addrs().ok().and_then(|mut i| i.next()))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "address did not resolve"))?;
        let socket = if server.is_ipv4() { UdpSocket::bind("0.0.0.0:0")? } else { UdpSocket::bind("[::]:0")? };
        let now = Instant::now();
        Self::with_socket(socket, cfg, Role::Client { server, salt: random_u64(), state: ClientState::Connecting, started: now, last_try: None, id: 0 })
    }

    fn with_socket(socket: UdpSocket, cfg: NetConfig, role: Role) -> io::Result<Self> {
        socket.set_nonblocking(true)?;
        Ok(Self::new(Transport::Udp(socket), cfg, role))
    }

    pub fn relayed_client(relay: Relay, cfg: NetConfig) -> Self {
        Self::new(Transport::Relay(relay), cfg, Role::Client {
            server: RELAY_PEER, salt: random_u64(), state: ClientState::Connecting,
            started: Instant::now(), last_try: None, id: 0,
        })
    }

    fn new(socket: Transport, cfg: NetConfig, role: Role) -> Self {
        Self { socket, cfg, role, peers: HashMap::new(), by_addr: HashMap::new(), events: Vec::new(), loss_state: random_u64() | 1, buf: vec![0; 2048] }
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        match &self.socket {
            Transport::Udp(socket) => socket.local_addr(),
            Transport::Relay(_) => Err(io::ErrorKind::Unsupported.into()),
        }
    }

    pub fn is_server(&self) -> bool {
        matches!(self.role, Role::Server { .. })
    }

    /// Server: 1. Client: the id assigned by the server (0 until connected).
    pub fn local_id(&self) -> PeerId {
        match &self.role {
            Role::Server { .. } => SERVER_PEER,
            Role::Client { id, .. } => *id,
        }
    }

    pub fn is_connected(&self) -> bool {
        match &self.role {
            Role::Server { .. } => true,
            Role::Client { state, .. } => *state == ClientState::Connected,
        }
    }

    /// Server: refuse (true → accept) new connections, e.g. while a match is running.
    pub fn set_accepting(&mut self, on: bool) {
        if let Role::Server { accepting, .. } = &mut self.role {
            *accepting = on;
        }
    }

    pub fn peers(&self) -> impl Iterator<Item = PeerId> + '_ {
        self.peers.keys().copied()
    }

    pub fn peer_addr(&self, peer: PeerId) -> Option<SocketAddr> {
        self.peers.get(&peer).map(|p| p.addr)
    }

    /// Smoothed round-trip time in seconds, once a non-retransmitted packet is acknowledged.
    pub fn rtt(&self, peer: PeerId) -> Option<f32> {
        self.peers.get(&peer).and_then(|p| p.rtt)
    }

    /// Queue a message; it goes out on the next [`Host::poll`]. Oversized unreliable messages
    /// are dropped (logged); reliable ones up to [`MAX_RELIABLE`] bytes are fragmented.
    pub fn send(&mut self, peer: PeerId, channel: Channel, data: &[u8]) {
        let Some(p) = self.peers.get_mut(&peer) else { return };
        match channel {
            Channel::Unreliable => {
                if data.len() > MAX_UNRELIABLE {
                    log::warn!("net: unreliable message of {} bytes dropped (max {MAX_UNRELIABLE})", data.len());
                    return;
                }
                p.unreliable.push(data.to_vec());
            }
            Channel::Reliable => {
                if data.len() > MAX_RELIABLE {
                    log::warn!("net: reliable message of {} bytes dropped (max {MAX_RELIABLE})", data.len());
                    return;
                }
                if data.len() <= FRAGMENT {
                    let seq = p.out_seq;
                    p.out_seq = p.out_seq.wrapping_add(1);
                    p.out.push_back(Pending { seq, flags: F_RELIABLE, frag: (0, 1), data: data.to_vec(), sent: None, first_sent: None, resent: false });
                } else {
                    let chunks: Vec<&[u8]> = data.chunks(FRAGMENT).collect();
                    let n = chunks.len() as u8;
                    for (i, c) in chunks.into_iter().enumerate() {
                        let seq = p.out_seq;
                        p.out_seq = p.out_seq.wrapping_add(1);
                        p.out.push_back(Pending {
                            seq,
                            flags: F_RELIABLE | F_FRAGMENT,
                            frag: (i as u8, n),
                            data: c.to_vec(),
                            sent: None,
                            first_sent: None,
                            resent: false,
                        });
                    }
                }
            }
        }
    }

    pub fn broadcast(&mut self, channel: Channel, data: &[u8]) {
        let ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for id in ids {
            self.send(id, channel, data);
        }
    }

    /// Unsent/unacknowledged reliable messages for a peer (back-pressure indicator).
    pub fn pending_reliable(&self, peer: PeerId) -> usize {
        self.peers.get(&peer).map(|p| p.out.len()).unwrap_or(0)
    }

    /// Gracefully drop one peer (it receives a disconnect notice).
    pub fn disconnect(&mut self, peer: PeerId) {
        if let Some(p) = self.peers.remove(&peer) {
            self.by_addr.remove(&p.addr);
            let mut pkt = self.header(K_DISCONNECT, p.token);
            pkt.truncate(13);
            for _ in 0..3 {
                self.raw_send(&pkt, p.addr);
            }
        }
    }

    /// Disconnect everyone (client: from the server). The host stays usable as a server.
    pub fn close(&mut self) {
        let ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for id in ids {
            self.disconnect(id);
        }
        if let Role::Client { state, .. } = &mut self.role {
            *state = ClientState::Closed;
        }
    }

    fn header(&self, kind: u8, token: u64) -> Vec<u8> {
        let mut v = Vec::with_capacity(MAX_DATAGRAM);
        v.extend_from_slice(&self.cfg.protocol_id.to_le_bytes());
        v.push(kind);
        v.extend_from_slice(&token.to_le_bytes());
        v
    }

    fn raw_send(&mut self, pkt: &[u8], addr: SocketAddr) {
        if self.cfg.simulated_loss > 0.0 {
            // xorshift64*
            let mut x = self.loss_state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.loss_state = x;
            let r = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u64 << 24) as f32;
            if r < self.cfg.simulated_loss {
                return;
            }
        }
        let socket = match &self.socket {
            Transport::Relay(relay) => return relay.send(pkt),
            Transport::Udp(socket) => socket,
        };
        if let Err(e) = socket.send_to(pkt, addr)
            && e.kind() != io::ErrorKind::WouldBlock {
                log::debug!("net: send to {addr} failed: {e}");
            }
    }

    /// Receive, run timers, flush queues. Returns everything that happened since the last call.
    pub fn poll(&mut self) -> Vec<NetEvent> {
        let now = Instant::now();
        self.receive(now);
        self.client_handshake(now);
        // Timeouts.
        let timeout = self.cfg.timeout;
        let dead: Vec<PeerId> = self.peers.iter().filter(|(_, p)| now.duration_since(p.last_recv) > timeout).map(|(id, _)| *id).collect();
        for id in dead {
            if let Some(p) = self.peers.remove(&id) {
                self.by_addr.remove(&p.addr);
            }
            if let Role::Client { state, .. } = &mut self.role {
                *state = ClientState::Closed;
            }
            self.events.push(NetEvent::Disconnected(id, DisconnectReason::Timeout));
        }
        self.flush(now);
        std::mem::take(&mut self.events)
    }

    fn client_handshake(&mut self, now: Instant) {
        let Role::Client { server, salt, state, started, last_try, .. } = &mut self.role else { return };
        if *state != ClientState::Connecting {
            return;
        }
        if now.duration_since(*started) > self.cfg.timeout {
            *state = ClientState::Closed;
            self.events.push(NetEvent::Disconnected(SERVER_PEER, DisconnectReason::Timeout));
            return;
        }
        if last_try.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(250)) {
            *last_try = Some(now);
            let (server, salt) = (*server, *salt);
            let pkt = self.header(K_CONNECT, salt);
            self.raw_send(&pkt, server);
        }
    }

    fn receive(&mut self, now: Instant) {
        // Bound the work of one frame, even while another peer is continuously sending.
        for _ in 0..512 {
            let received = match &self.socket {
                Transport::Udp(socket) => socket.recv_from(&mut self.buf),
                Transport::Relay(relay) => {
                    let Some(packet) = relay.receive() else { break };
                    self.buf[..packet.len()].copy_from_slice(&packet);
                    Ok((packet.len(), RELAY_PEER))
                }
            };
            let (n, from) = match received {
                Ok(v) => v,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::ConnectionReset => continue, // ICMP on Windows
                Err(e) => {
                    log::debug!("net: recv error {e}");
                    break;
                }
            };
            if !(13..=MAX_DATAGRAM).contains(&n) {
                continue;
            }
            let pkt = self.buf[..n].to_vec();
            let proto = u32::from_le_bytes(pkt[0..4].try_into().unwrap());
            let kind = pkt[4];
            let token = u64::from_le_bytes(pkt[5..13].try_into().unwrap());
            if proto != self.cfg.protocol_id {
                if kind == K_CONNECT && self.is_server() {
                    // Different game version: tell the client instead of letting it time out.
                    let mut deny = pkt[..13].to_vec();
                    deny[4] = K_DENY;
                    self.raw_send(&deny, from);
                }
                continue;
            }
            match kind {
                K_CONNECT => self.on_connect(from, token, now),
                K_ACCEPT => self.on_accept(from, token, &pkt[13..], now),
                K_DENY => {
                    if let Role::Client { server, salt, state, .. } = &mut self.role
                        && from == *server && token == *salt && *state == ClientState::Connecting {
                            *state = ClientState::Closed;
                            self.events.push(NetEvent::Disconnected(SERVER_PEER, DisconnectReason::Refused));
                        }
                }
                K_DISCONNECT => {
                    if let Some(&id) = self.by_addr.get(&from)
                        && self.peers.get(&id).is_some_and(|p| p.token == token) {
                            self.peers.remove(&id);
                            self.by_addr.remove(&from);
                            if let Role::Client { state, .. } = &mut self.role {
                                *state = ClientState::Closed;
                            }
                            self.events.push(NetEvent::Disconnected(id, DisconnectReason::Closed));
                        }
                }
                K_DATA => self.on_data(from, token, &pkt, now),
                _ => {}
            }
        }
    }

    fn on_connect(&mut self, from: SocketAddr, salt: u64, now: Instant) {
        let Role::Server { accepting, next_id } = &mut self.role else { return };
        if let Some(&id) = self.by_addr.get(&from) {
            // Retransmitted request: repeat the accept.
            let token = self.peers[&id].token;
            let mut pkt = self.header(K_ACCEPT, salt);
            pkt.extend_from_slice(&token.to_le_bytes());
            pkt.extend_from_slice(&id.to_le_bytes());
            self.raw_send(&pkt, from);
            return;
        }
        if !*accepting || self.peers.len() >= self.cfg.max_peers {
            let pkt = self.header(K_DENY, salt);
            self.raw_send(&pkt, from);
            return;
        }
        let id = *next_id;
        *next_id += 1;
        let token = random_u64() ^ salt.rotate_left(17);
        self.peers.insert(id, Peer::new(from, token, now));
        self.by_addr.insert(from, id);
        let mut pkt = self.header(K_ACCEPT, salt);
        pkt.extend_from_slice(&token.to_le_bytes());
        pkt.extend_from_slice(&id.to_le_bytes());
        self.raw_send(&pkt, from);
        self.events.push(NetEvent::Connected(id));
    }

    fn on_accept(&mut self, from: SocketAddr, salt_echo: u64, rest: &[u8], now: Instant) {
        let Role::Client { server, salt, state, id, .. } = &mut self.role else { return };
        if from != *server || salt_echo != *salt || *state != ClientState::Connecting || rest.len() < 12 {
            return;
        }
        let token = u64::from_le_bytes(rest[0..8].try_into().unwrap());
        *id = u32::from_le_bytes(rest[8..12].try_into().unwrap());
        *state = ClientState::Connected;
        self.peers.insert(SERVER_PEER, Peer::new(from, token, now));
        self.by_addr.insert(from, SERVER_PEER);
        self.events.push(NetEvent::Connected(SERVER_PEER));
    }

    fn on_data(&mut self, from: SocketAddr, token: u64, pkt: &[u8], now: Instant) {
        let Some(&id) = self.by_addr.get(&from) else { return };
        let Some(p) = self.peers.get_mut(&id) else { return };
        if p.token != token || pkt.len() < HEADER {
            return;
        }
        p.last_recv = now;
        let cum = u16::from_le_bytes([pkt[13], pkt[14]]);
        let bits = u32::from_le_bytes(pkt[15..19].try_into().unwrap());
        p.on_ack(cum, bits, now);
        let mut i = HEADER;
        let mut delivered = Vec::new();
        while i + MSG_HEADER <= pkt.len() {
            let flags = pkt[i];
            let seq = u16::from_le_bytes([pkt[i + 1], pkt[i + 2]]);
            let len = u16::from_le_bytes([pkt[i + 3], pkt[i + 4]]) as usize;
            let frag = (pkt[i + 5], pkt[i + 6]);
            i += MSG_HEADER;
            if i + len > pkt.len() {
                break;
            }
            let data = pkt[i..i + len].to_vec();
            i += len;
            if flags & F_RELIABLE != 0 {
                p.on_reliable(seq, flags, frag, data, &mut delivered);
                for d in delivered.drain(..) {
                    self.events.push(NetEvent::Message { peer: id, channel: Channel::Reliable, data: d });
                }
            } else {
                self.events.push(NetEvent::Message { peer: id, channel: Channel::Unreliable, data });
            }
        }
    }

    /// Flush messages produced while handling events without an additional
    /// receive poll or a one-tick delay in fixed-rate servers.
    pub fn flush_outgoing(&mut self) {
        self.flush(Instant::now());
    }

    fn flush(&mut self, now: Instant) {
        let keepalive = self.cfg.keepalive;
        let ids: Vec<PeerId> = self.peers.keys().copied().collect();
        for id in ids {
            let mut packets: Vec<Vec<u8>> = Vec::new();
            let (addr, token) = {
                let p = &self.peers[&id];
                (p.addr, p.token)
            };
            let header = self.header(K_DATA, token);
            let p = self.peers.get_mut(&id).unwrap();
            let (cum, bits) = p.ack_fields();
            let new_packet = |hdr: &Vec<u8>| {
                let mut v = hdr.clone();
                v.extend_from_slice(&cum.to_le_bytes());
                v.extend_from_slice(&bits.to_le_bytes());
                v
            };
            let mut cur = new_packet(&header);
            let rto = Duration::from_secs_f32((p.rtt.unwrap_or(0.1) * 1.5 + 0.03).clamp(0.05, 1.0));
            let window_end = p.out.front().map(|f| f.seq.wrapping_add(SEND_WINDOW));
            for m in p.out.iter_mut() {
                if let Some(end) = window_end
                    && !seq_le(m.seq, end) {
                        break;
                    }
                let due = m.sent.is_none_or(|t| now.duration_since(t) >= rto);
                if !due {
                    continue;
                }
                if cur.len() + MSG_HEADER + m.data.len() > MAX_DATAGRAM {
                    packets.push(std::mem::replace(&mut cur, new_packet(&header)));
                }
                cur.push(m.flags);
                cur.extend_from_slice(&m.seq.to_le_bytes());
                cur.extend_from_slice(&(m.data.len() as u16).to_le_bytes());
                cur.push(m.frag.0);
                cur.push(m.frag.1);
                cur.extend_from_slice(&m.data);
                if m.sent.is_some() {
                    m.resent = true;
                } else {
                    m.first_sent = Some(now);
                }
                m.sent = Some(now);
            }
            for d in p.unreliable.drain(..) {
                if cur.len() + MSG_HEADER + d.len() > MAX_DATAGRAM {
                    packets.push(std::mem::replace(&mut cur, new_packet(&header)));
                }
                cur.push(0);
                cur.extend_from_slice(&[0, 0]);
                cur.extend_from_slice(&(d.len() as u16).to_le_bytes());
                cur.extend_from_slice(&[0, 1]);
                cur.extend_from_slice(&d);
            }
            if cur.len() > HEADER || p.ack_pending || now.duration_since(p.last_send) >= keepalive {
                packets.push(cur);
            }
            if !packets.is_empty() {
                p.ack_pending = false;
                p.last_send = now;
            }
            for pkt in packets {
                self.raw_send(&pkt, addr);
            }
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.close();
    }
}

/// Little-endian byte writer for game messages.
#[derive(Default, Clone, Debug)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.buf.push(v);
        self
    }
    pub fn bool(&mut self, v: bool) -> &mut Self {
        self.u8(v as u8)
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn i16(&mut self, v: i16) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    /// UTF-8 string with a u8 length prefix (truncated to 255 bytes on a char boundary).
    pub fn str(&mut self, s: &str) -> &mut Self {
        let mut end = s.len().min(255);
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        self.u8(end as u8);
        self.buf.extend_from_slice(&s.as_bytes()[..end]);
        self
    }
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(b);
        self
    }
    pub fn finish(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.buf)
    }
}

/// Bounds-checked reader matching [`Writer`]; every getter returns `None` past the end, so
/// malformed packets from the network can never panic the game.
#[derive(Clone, Debug)]
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.data.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(s)
    }
    pub fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    pub fn bool(&mut self) -> Option<bool> {
        self.u8().map(|b| b != 0)
    }
    pub fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
    }
    pub fn i16(&mut self) -> Option<i16> {
        self.take(2).map(|b| i16::from_le_bytes([b[0], b[1]]))
    }
    pub fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }
    pub fn f32(&mut self) -> Option<f32> {
        self.take(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).filter(|v| v.is_finite())
    }
    pub fn str(&mut self) -> Option<String> {
        let n = self.u8()? as usize;
        self.take(n).map(|b| String::from_utf8_lossy(b).into_owned())
    }
    pub fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_starts_with_a_real_measurement_and_ignores_retries() {
        let now = Instant::now();
        let mut peer = Peer::new("127.0.0.1:1".parse().unwrap(), 0, now);
        assert!(peer.rtt.is_none());
        for (seq, ms) in [(0, 8), (1, 500), (2, 24)] {
            peer.out.push_back(Pending {
                seq, flags: F_RELIABLE, frag: (0, 1), data: vec![],
                sent: Some(now), first_sent: Some(now), resent: seq == 1,
            });
            peer.on_ack(seq, 0, now + Duration::from_millis(ms));
            let expected = if seq == 2 { 0.010 } else { 0.008 };
            assert!((peer.rtt.unwrap() - expected).abs() < 0.00001);
        }
    }

    #[test]
    fn malformed_fragments_cannot_grow_or_finish_a_different_message() {
        let mut peer = Peer::new("127.0.0.1:1".parse().unwrap(), 0, Instant::now());
        let mut out = Vec::new();
        for (seq, frag) in [(0, 2), (1, 3), (255, 255), (1, 2)].into_iter().enumerate() {
            peer.on_reliable(seq as u16, F_RELIABLE | F_FRAGMENT, frag, vec![0; FRAGMENT], &mut out);
        }
        assert!(peer.assembling.is_empty() && out.is_empty());
        peer.on_reliable(4, F_RELIABLE, (0, 1), vec![4], &mut out);
        assert_eq!(out, vec![vec![4]]);
    }

    fn pump(a: &mut Host, b: &mut Host, rounds: usize) -> (Vec<NetEvent>, Vec<NetEvent>) {
        let (mut ea, mut eb) = (Vec::new(), Vec::new());
        for _ in 0..rounds {
            ea.extend(a.poll());
            eb.extend(b.poll());
            std::thread::sleep(Duration::from_millis(2));
        }
        (ea, eb)
    }

    fn pair(loss: f32) -> (Host, Host) {
        let cfg = NetConfig { simulated_loss: loss, ..Default::default() };
        let server = Host::server(0, cfg.clone()).unwrap();
        let port = server.local_addr().unwrap().port();
        let client = Host::client(&format!("127.0.0.1:{port}"), cfg).unwrap();
        (server, client)
    }

    #[test]
    fn connects_and_exchanges() {
        let (mut s, mut c) = pair(0.0);
        let (es, ec) = pump(&mut s, &mut c, 20);
        assert!(es.contains(&NetEvent::Connected(2)), "{es:?}");
        assert!(ec.contains(&NetEvent::Connected(SERVER_PEER)), "{ec:?}");
        assert_eq!(c.local_id(), 2);
        c.send(SERVER_PEER, Channel::Reliable, b"hello");
        s.send(2, Channel::Unreliable, b"state");
        let (es, ec) = pump(&mut s, &mut c, 10);
        assert!(es.contains(&NetEvent::Message { peer: 2, channel: Channel::Reliable, data: b"hello".to_vec() }));
        assert!(ec.contains(&NetEvent::Message { peer: SERVER_PEER, channel: Channel::Unreliable, data: b"state".to_vec() }));
    }

    #[test]
    fn reliable_survives_loss_in_order_with_fragments() {
        let (mut s, mut c) = pair(0.3);
        // Lose the first request and accept without randomly losing every retry in the test window.
        c.loss_state = 1;
        s.loss_state = 5;
        let mut connected = false;
        for _ in 0..400 {
            pump(&mut s, &mut c, 1);
            if c.is_connected() {
                connected = true;
                break;
            }
        }
        assert!(connected, "handshake under loss");
        let big: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
        for i in 0..300u32 {
            c.send(SERVER_PEER, Channel::Reliable, &i.to_le_bytes());
            if i == 150 {
                c.send(SERVER_PEER, Channel::Reliable, &big);
            }
        }
        let mut got: Vec<Vec<u8>> = Vec::new();
        for _ in 0..3000 {
            let (es, _) = pump(&mut s, &mut c, 1);
            for e in es {
                if let NetEvent::Message { data, channel: Channel::Reliable, .. } = e {
                    got.push(data);
                }
            }
            if got.len() == 301 {
                break;
            }
        }
        assert_eq!(got.len(), 301, "all reliable messages delivered");
        let mut k = 0u32;
        for m in &got {
            if m.len() == big.len() {
                assert_eq!(m, &big);
                assert_eq!(k, 151);
            } else {
                assert_eq!(u32::from_le_bytes(m[..4].try_into().unwrap()), k);
                k += 1;
            }
        }
    }

    #[test]
    fn refuses_when_closed_and_reports_disconnect() {
        let (mut s, mut c) = pair(0.0);
        s.set_accepting(false);
        let (_, ec) = pump(&mut s, &mut c, 20);
        assert!(ec.contains(&NetEvent::Disconnected(SERVER_PEER, DisconnectReason::Refused)), "{ec:?}");

        s.set_accepting(true);
        let port = s.local_addr().unwrap().port();
        let mut c = Host::client(&format!("127.0.0.1:{port}"), NetConfig::default()).unwrap();
        pump(&mut s, &mut c, 20);
        c.close();
        let (es, _) = pump(&mut s, &mut c, 10);
        assert!(es.iter().any(|e| matches!(e, NetEvent::Disconnected(_, DisconnectReason::Closed))), "{es:?}");
    }

    #[test]
    fn wrong_protocol_is_refused() {
        let s_cfg = NetConfig { protocol_id: 7, ..Default::default() };
        let mut s = Host::server(0, s_cfg).unwrap();
        let port = s.local_addr().unwrap().port();
        let mut c = Host::client(&format!("127.0.0.1:{port}"), NetConfig { protocol_id: 8, ..Default::default() }).unwrap();
        let (_, ec) = pump(&mut s, &mut c, 20);
        assert!(ec.contains(&NetEvent::Disconnected(SERVER_PEER, DisconnectReason::Refused)), "{ec:?}");
    }

    #[test]
    fn relay_connects_without_a_udp_socket_and_isolates_attempts() {
        let (game, worker) = Relay::pair();
        let mut client = Host::relayed_client(game, NetConfig::default());
        assert!(client.local_addr().is_err());
        client.poll();
        let mut reply = worker.receive().unwrap();
        assert_eq!(reply[4], K_CONNECT);
        reply[4] = K_ACCEPT;
        reply.extend_from_slice(&55u64.to_le_bytes());
        reply.extend_from_slice(&2u32.to_le_bytes());
        worker.send(&reply);
        assert_eq!(client.poll(), vec![NetEvent::Connected(SERVER_PEER)]);
        let (next, _) = Relay::pair();
        worker.send(&reply);
        assert!(next.receive().is_none());
        client.close();
        assert!(std::iter::from_fn(|| worker.receive()).any(|p| p[4] == K_DISCONNECT));
    }

    #[test]
    fn reader_is_bounds_checked() {
        let mut w = Writer::new();
        w.u8(3).u16(500).i16(-7).u32(9).f32(1.5).str("Оператор").bool(true);
        let bytes = w.finish();
        let mut r = Reader::new(&bytes);
        assert_eq!((r.u8(), r.u16(), r.i16(), r.u32(), r.f32()), (Some(3), Some(500), Some(-7), Some(9), Some(1.5)));
        assert_eq!(r.str().as_deref(), Some("Оператор"));
        assert_eq!(r.bool(), Some(true));
        assert_eq!(r.u8(), None);
        let mut r = Reader::new(&bytes[..2]);
        assert_eq!(r.u8(), Some(3));
        assert_eq!(r.u16(), None);
        assert_eq!(Reader::new(&f32::NAN.to_le_bytes()).f32(), None);
    }
}
