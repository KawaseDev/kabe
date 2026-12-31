use anyhow::{Context, Result, bail};
use glam::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};

pub const VFLAG_POS: u32 = 0x0000_0001;
pub const VFLAG_NORMAL: u32 = 0x0000_0002;
pub const VFLAG_TANGENT: u32 = 0x0000_0004;
pub const VFLAG_UV: u32 = 0x0000_0008;
pub const VFLAG_TEXCOORD_VEC4: u32 = 0x0000_0020;
pub const VFLAG_POS_VEC4: u32 = 0x0001_0000;
pub const VFLAG_BLEND_INDICES: u32 = 0x0080_0000;
pub const VFLAG_BLEND_WEIGHTS: u32 = 0x0100_0000;

/// Decomposed bone local transform (position, Euler XYZ radians, scale).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneTrs {
    pub pos: Vec3,
    pub rot: Vec3,
    pub scale: Vec3,
}

impl Default for BoneTrs {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            rot: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }
}

impl BoneTrs {
    /// Decompose a column-major affine matrix into translation, Euler XYZ rotation, and scale.
    pub fn from_mat4(m: Mat4) -> Self {
        let pos = m.col(3).truncate();
        let mut c0 = m.col(0).truncate();
        let mut c1 = m.col(1).truncate();
        let mut c2 = m.col(2).truncate();

        let mut sx = c0.length();
        let sy = c1.length();
        let sz = c2.length();

        if sx > 1e-8 {
            c0 /= sx;
        } else {
            c0 = Vec3::X;
            sx = 0.0;
        }
        if sy > 1e-8 {
            c1 /= sy;
        } else {
            c1 = Vec3::Y;
        }
        if sz > 1e-8 {
            c2 /= sz;
        } else {
            c2 = Vec3::Z;
        }

        let mut rot_mat = Mat3::from_cols(c0, c1, c2);
        if rot_mat.determinant() < 0.0 {
            sx = -sx;
            c0 = -c0;
            rot_mat = Mat3::from_cols(c0, c1, c2);
        }

        // EulerRot::ZYX decomposes R = Rz * Ry * Rx (intrinsic ZYX == extrinsic XYZ).
        let (rz, ry, rx) = Quat::from_mat3(&rot_mat).to_euler(EulerRot::ZYX);
        Self {
            pos,
            rot: Vec3::new(rx, ry, rz),
            scale: Vec3::new(sx, sy, sz),
        }
    }

    /// Compose back into a column-major local transform matrix (`T * Rz * Ry * Rx * S`).
    #[inline]
    pub fn to_mat4(&self) -> Mat4 {
        let q = Quat::from_euler(EulerRot::ZYX, self.rot.z, self.rot.y, self.rot.x);
        Mat4::from_scale_rotation_translation(self.scale, q, self.pos)
    }

    #[inline]
    pub fn lerp(a: Self, b: Self, t: f32) -> Self {
        Self {
            pos: a.pos.lerp(b.pos, t),
            rot: Vec3::new(
                a.rot.x + shortest_angle_delta(a.rot.x, b.rot.x) * t,
                a.rot.y + shortest_angle_delta(a.rot.y, b.rot.y) * t,
                a.rot.z + shortest_angle_delta(a.rot.z, b.rot.z) * t,
            ),
            scale: a.scale.lerp(b.scale, t),
        }
    }
}

#[inline]
fn shortest_angle_delta(from: f32, to: f32) -> f32 {
    let mut d = (to - from).rem_euclid(std::f32::consts::TAU);
    if d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    }
    d
}

/// Unpacked vertex of a Wallpaper Engine `.mdl` puppet mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PuppetVertex {
    pub pos: Vec3,
    pub normal: Vec3,
    pub tangent: Vec4,
    pub blend_indices: [u32; 4],
    pub blend_weights: [f32; 4],
    pub uv: Vec2,
    /// Secondary texture coordinates (`.zw` of `VFLAG_TEXCOORD_VEC4`), defaults to `Vec2::ZERO`.
    pub uv_extra: Vec2,
}

impl Default for PuppetVertex {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            normal: Vec3::Z,
            tangent: Vec4::new(1.0, 0.0, 0.0, 1.0),
            blend_indices: [0; 4],
            blend_weights: [1.0, 0.0, 0.0, 0.0],
            uv: Vec2::ZERO,
            uv_extra: Vec2::ZERO,
        }
    }
}

/// One renderable or auxiliary (`submesh_kind == 2` blend/channelmap) submesh in an `.mdl` file.
#[derive(Debug, Clone)]
pub struct MdlSubmesh {
    pub material_path: String,
    /// `0` = primary mesh, `2` = `puppettexturechannels` blend overlay.
    pub submesh_kind: u32,
    pub blend_channel_count: u32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub vertex_flags: u32,
    pub vertices: Vec<PuppetVertex>,
    pub indices: Vec<u16>,
}

/// Skeleton bone parsed from `MDLS0002/0003/0004`.
#[derive(Debug, Clone)]
pub struct Bone {
    pub name: String,
    pub flags: u32,
    pub parent: i32,
    pub local_bind: Mat4,
    pub bind_trs: BoneTrs,
    pub bind_world: Mat4,
    pub bind_inverse: Mat4,
    pub sim_json: String,
}

/// Bone attachment point parsed from `MDAT0001`.
#[derive(Debug, Clone)]
pub struct PuppetAttachment {
    pub bone_index: u16,
    pub name: String,
    pub local_mat: Mat4,
}

/// Playback wrap mode for puppet animation clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClipMode {
    #[default]
    Loop,
    Mirror,
    Single,
}

impl ClipMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "mirror" => Self::Mirror,
            "single" => Self::Single,
            _ => Self::Loop,
        }
    }
}

/// Animation clip parsed from `MDLA0003/0004/0006`.
#[derive(Debug, Clone)]
pub struct PuppetClip {
    pub id: u32,
    pub name: String,
    pub mode: ClipMode,
    pub fps: f32,
    /// Number of frame intervals (`keyframe_count == length + 1`).
    pub length: u32,
    pub num_bones: u32,
    /// `tracks[track_idx][keyframe_idx]` (may contain `num_bones + num_extra_constraints` tracks).
    pub tracks: Vec<Vec<BoneTrs>>,
    /// Auxiliary per-frame scalar tracks (e.g. `puppettexturechannels` blend weights).
    pub extra_tracks: Vec<Vec<f32>>,
    /// Optional per-bone alpha keyframes from `MDLA0006`.
    pub alpha_tracks: Vec<Vec<f32>>,
}

impl PuppetClip {
    fn sample_frame_cursor(&self, time: f32) -> f32 {
        let frames = self.length as f32;
        let raw_frame = time * self.fps;
        match self.mode {
            ClipMode::Loop => raw_frame.rem_euclid(frames),
            ClipMode::Mirror => {
                let period = frames * 2.0;
                let m = raw_frame.rem_euclid(period);
                if m <= frames { m } else { period - m }
            }
            ClipMode::Single => raw_frame.clamp(0.0, frames),
        }
    }

    fn sample_scalar_track(&self, track: &[f32], time: f32) -> Option<f32> {
        let kf_count = track.len();
        if kf_count == 0 {
            return None;
        }
        if kf_count == 1 || self.length == 0 || self.fps <= 0.0 {
            return Some(track[0]);
        }
        let f = self.sample_frame_cursor(time);
        let i0 = (f.floor() as usize).min(kf_count - 1);
        let i1 = (i0 + 1).min(kf_count - 1);
        let frac = (f - f.floor()).clamp(0.0, 1.0);
        Some(track[i0] + (track[i1] - track[i0]) * frac)
    }

    /// Sample a bone's local TRS at `time` seconds according to the clip's playback mode.
    pub fn sample_bone(&self, bone_idx: usize, time: f32) -> Option<BoneTrs> {
        let track = self.tracks.get(bone_idx)?;
        let kf_count = track.len();
        if kf_count == 0 {
            return None;
        }
        if kf_count == 1 || self.length == 0 || self.fps <= 0.0 {
            return Some(track[0]);
        }

        let f = self.sample_frame_cursor(time);
        let i0 = (f.floor() as usize).min(kf_count - 1);
        let i1 = (i0 + 1).min(kf_count - 1);
        let frac = (f - f.floor()).clamp(0.0, 1.0);
        Some(BoneTrs::lerp(track[i0], track[i1], frac))
    }
}

/// Index range of one puppet part. Parts are drawn in list order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PuppetPart {
    pub first_index: u32,
    pub index_count: u32,
}

/// Puppet clipping mask: `targets` only show where `sources` are visible and `mask` is painted.
/// Both lists index into [`MdlFile::parts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PuppetClipMask {
    pub mask: String,
    pub targets: Vec<u32>,
    pub sources: Vec<u32>,
}

/// Fully parsed Wallpaper Engine `.mdl` puppet mesh, skeleton, attachments, and animations.
#[derive(Debug, Clone)]
pub struct MdlFile {
    pub version: u32,
    pub header_flags: u32,
    pub material_path: String,
    pub vertex_flags: u32,
    pub vertices: Vec<PuppetVertex>,
    pub indices: Vec<u16>,
    /// All parsed submeshes (including `submesh_kind == 2` blend overlays).
    pub submeshes: Vec<MdlSubmesh>,
    pub parts: Vec<PuppetPart>,
    pub clip_masks: Vec<PuppetClipMask>,
    pub bones: Vec<Bone>,
    /// Optional assembled rest poses from `MDLS0002` tail (`bone_count` local matrices).
    pub default_local_poses: Option<Vec<Mat4>>,
    pub num_extra_constraints: u16,
    pub attachments: Vec<PuppetAttachment>,
    pub clips: Vec<PuppetClip>,
}

struct MdlReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> MdlReader<'a> {
    fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("integer overflow in MDL reader")?;
        if end > self.buf.len() {
            bail!(
                "unexpected EOF in MDL reading {len} bytes at {} (len={})",
                self.pos,
                self.buf.len()
            );
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_vec2(&mut self) -> Result<Vec2> {
        Ok(Vec2::new(self.read_f32()?, self.read_f32()?))
    }

    fn read_vec3(&mut self) -> Result<Vec3> {
        Ok(Vec3::new(
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ))
    }

    fn read_vec4(&mut self) -> Result<Vec4> {
        Ok(Vec4::new(
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ))
    }

    fn read_mat4(&mut self) -> Result<Mat4> {
        let mut arr = [0.0f32; 16];
        for v in &mut arr {
            *v = self.read_f32()?;
        }
        Ok(Mat4::from_cols_array(&arr))
    }

    fn read_cstring(&mut self) -> Result<String> {
        let rem = &self.buf[self.pos..];
        let nul = rem
            .iter()
            .position(|&b| b == 0)
            .context("unterminated cstring in MDL")?;
        let s = String::from_utf8_lossy(&rem[..nul]).into_owned();
        self.pos += nul + 1;
        Ok(s)
    }
}

fn is_chunk_header_at(buf: &[u8], off: usize) -> Option<([u8; 4], u32, usize)> {
    if off + 13 > buf.len() {
        return None;
    }
    let prefix = &buf[off..off + 4];
    if !matches!(prefix, b"MDLS" | b"MDAT" | b"MDLA" | b"MDLE") {
        return None;
    }
    if buf[off + 8] != 0 || !buf[off + 4..off + 8].iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let ver_str = std::str::from_utf8(&buf[off + 4..off + 8]).ok()?;
    let ver = ver_str.parse::<u32>().ok()?;
    let next_off = u32::from_le_bytes([
        buf[off + 9],
        buf[off + 10],
        buf[off + 11],
        buf[off + 12],
    ]) as usize;
    if next_off <= off || next_off > buf.len() {
        return None;
    }
    Some(([prefix[0], prefix[1], prefix[2], prefix[3]], ver, next_off))
}

fn find_first_chunk(buf: &[u8], start: usize) -> Option<usize> {
    if start + 13 > buf.len() {
        return None;
    }
    let mut i = start;
    let limit = buf.len() - 13;
    while i <= limit {
        if buf[i] == b'M' && buf[i + 1] == b'D' && is_chunk_header_at(buf, i).is_some() {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn vertex_stride(vflags: u32) -> usize {
    let mut stride = 0usize;
    if (vflags & VFLAG_POS_VEC4) != 0 {
        stride += 16;
    } else if (vflags & VFLAG_POS) != 0 {
        stride += 12;
    }
    if (vflags & VFLAG_NORMAL) != 0 {
        stride += 12;
    }
    if (vflags & VFLAG_TANGENT) != 0 {
        stride += 16;
    }
    if (vflags & VFLAG_BLEND_INDICES) != 0 {
        stride += 16;
    }
    if (vflags & VFLAG_BLEND_WEIGHTS) != 0 {
        stride += 16;
    }
    if (vflags & VFLAG_UV) != 0 {
        stride += 8;
    }
    if (vflags & VFLAG_TEXCOORD_VEC4) != 0 {
        stride += 16;
    }
    stride
}

impl MdlFile {
    /// Parse a `.mdl` file from its raw bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = MdlReader::new(bytes, 0);
        let magic = r.read_bytes(9)?;
        let version = match magic {
            b"MDLV0013\0" => 13u32,
            b"MDLV0016\0" => 16u32,
            b"MDLV0017\0" => 17u32,
            b"MDLV0019\0" => 19u32,
            b"MDLV0021\0" => 21u32,
            b"MDLV0023\0" => 23u32,
            other => bail!(
                "unsupported MDL magic: {:?}",
                String::from_utf8_lossy(other)
            ),
        };

        let header_flags = r.read_u32()?;
        let material_count = r.read_u32()?.max(1) as usize;
        let submesh_count = r.read_u32()? as usize;
        if submesh_count > 256 || material_count > 256 {
            bail!("MDL submesh_count ({submesh_count}) or material_count ({material_count}) exceeds cap");
        }

        let mut submeshes = Vec::with_capacity(submesh_count.max(1));
        for sm_idx in 0..submesh_count.max(1) {
            let sm_mat = match r.read_cstring() {
                Ok(s) => s,
                Err(_) if sm_idx > 0 => break,
                Err(e) => return Err(e),
            };
            for _ in 1..material_count {
                let _alt_mat = r.read_cstring()?;
            }

            let submesh_kind = match r.read_u32() {
                Ok(k) => k,
                Err(_) if sm_idx > 0 => break,
                Err(e) => return Err(e),
            };
            let blend_channel_count = if submesh_kind == 2 {
                r.read_u32()?
            } else {
                0
            };

            // AABB: MDLV0013/0016 omit aabb_min/max (24 bytes) and vertex_flags.
            let (aabb_min, aabb_max, sm_vflags) = if version <= 16 {
                let vf = if version == 13 {
                    VFLAG_POS | VFLAG_BLEND_INDICES | VFLAG_BLEND_WEIGHTS | VFLAG_UV
                } else {
                    r.read_u32()?
                };
                (Vec3::ZERO, Vec3::ZERO, vf)
            } else {
                let min_v = r.read_vec3()?;
                let max_v = r.read_vec3()?;
                let vf = r.read_u32()?;
                (min_v, max_v, vf)
            };

            let vertex_byte_len = r.read_u32()? as usize;
            let stride = vertex_stride(sm_vflags);
            if stride == 0 {
                if sm_idx == 0 {
                    bail!("MDL has zero vertex stride for flags {sm_vflags:#x}");
                }
                break;
            }
            if vertex_byte_len % stride != 0 {
                if sm_idx == 0 {
                    bail!(
                        "MDL vertex_byte_len ({vertex_byte_len}) is not divisible by stride ({stride}) for flags {sm_vflags:#x}"
                    );
                }
                break;
            }
            let vertex_count = vertex_byte_len / stride;
            let vdata = r.read_bytes(vertex_byte_len)?;
            let mut vr = MdlReader::new(vdata, 0);
            let mut sm_vertices = Vec::with_capacity(vertex_count);
            for _ in 0..vertex_count {
                let mut v = PuppetVertex::default();
                if (sm_vflags & VFLAG_POS_VEC4) != 0 {
                    v.pos = vr.read_vec4()?.truncate();
                } else if (sm_vflags & VFLAG_POS) != 0 {
                    v.pos = vr.read_vec3()?;
                }
                if (sm_vflags & VFLAG_NORMAL) != 0 {
                    v.normal = vr.read_vec3()?;
                }
                if (sm_vflags & VFLAG_TANGENT) != 0 {
                    v.tangent = vr.read_vec4()?;
                }
                if (sm_vflags & VFLAG_BLEND_INDICES) != 0 {
                    v.blend_indices = [
                        vr.read_u32()?,
                        vr.read_u32()?,
                        vr.read_u32()?,
                        vr.read_u32()?,
                    ];
                }
                if (sm_vflags & VFLAG_BLEND_WEIGHTS) != 0 {
                    v.blend_weights = [
                        vr.read_f32()?,
                        vr.read_f32()?,
                        vr.read_f32()?,
                        vr.read_f32()?,
                    ];
                }
                // UV is ALWAYS last in WE vertex layout
                if (sm_vflags & VFLAG_UV) != 0 {
                    v.uv = vr.read_vec2()?;
                }
                if (sm_vflags & VFLAG_TEXCOORD_VEC4) != 0 {
                    v.uv = vr.read_vec2()?;
                    v.uv_extra = vr.read_vec2()?;
                }
                sm_vertices.push(v);
            }

            // Index buffer
            let index_byte_len = r.read_u32()? as usize;
            if index_byte_len % 2 != 0 {
                if sm_idx == 0 {
                    bail!("MDL index_byte_len ({index_byte_len}) is not a multiple of 2");
                }
                break;
            }
            let index_count = index_byte_len / 2;
            let idata = r.read_bytes(index_byte_len)?;
            let mut ir = MdlReader::new(idata, 0);
            let mut sm_indices = Vec::with_capacity(index_count);
            for _ in 0..index_count {
                sm_indices.push(ir.read_u16()?);
            }

            // MDLV0023 appends a 6-byte trailer after every submesh.
            if version >= 23 && r.pos + 6 <= bytes.len() && submesh_count > 1 {
                let _ = r.read_bytes(6)?;
            }

            submeshes.push(MdlSubmesh {
                material_path: sm_mat,
                submesh_kind,
                blend_channel_count,
                aabb_min,
                aabb_max,
                vertex_flags: sm_vflags,
                vertices: sm_vertices,
                indices: sm_indices,
            });
        }

        let (parts, clip_masks) = if version >= 21 && submeshes.len() == 1 {
            parse_parts(&mut r, version).unwrap_or_default()
        } else {
            Default::default()
        };

        let primary = submeshes.first().cloned().context("MDL has zero submeshes")?;
        let material_path = primary.material_path;
        let vertex_flags = primary.vertex_flags;
        let vertices = primary.vertices;
        let indices = primary.indices;

        // Walk trailing chunks: MDLS -> MDAT -> MDLA -> MDLE
        let mut bones: Vec<Bone> = Vec::new();
        let mut default_local_poses: Option<Vec<Mat4>> = None;
        let mut num_extra_constraints: u16 = 0;
        let mut attachments: Vec<PuppetAttachment> = Vec::new();
        let mut clips: Vec<PuppetClip> = Vec::new();

        if let Some(mut cur) = find_first_chunk(bytes, r.pos) {
            while let Some((tag, chunk_ver, next_off)) = is_chunk_header_at(bytes, cur) {
                let chunk_slice = &bytes[cur + 13..next_off];
                match &tag {
                    b"MDLS" => {
                        let (parsed_bones, extra, def_poses) = parse_mdls(chunk_slice)?;
                        bones = parsed_bones;
                        num_extra_constraints = extra;
                        default_local_poses = def_poses;
                    }
                    b"MDAT" => {
                        attachments = parse_mdat(chunk_slice)?;
                    }
                    b"MDLA" => {
                        clips = parse_mdla(chunk_slice, chunk_ver)?;
                    }
                    b"MDLE" => {
                        // Animation expressions/events chunk: skipped cleanly via next_off.
                    }
                    _ => {}
                }
                if next_off <= cur || next_off + 13 > bytes.len() {
                    break;
                }
                cur = next_off;
            }
        }

        Ok(Self {
            version,
            header_flags,
            material_path,
            vertex_flags,
            vertices,
            indices,
            submeshes,
            parts,
            clip_masks,
            bones,
            default_local_poses,
            num_extra_constraints,
            attachments,
            clips,
        })
    }

    pub fn find_clip_by_id(&self, id: i32) -> Option<&PuppetClip> {
        if id < 0 {
            return None;
        }
        self.clips.iter().find(|c| c.id == id as u32)
    }

    /// Evaluate world-space bone matrices for animation layers `(clip_id, rate, blend, time_offset)` at `time` (additive).
    pub fn evaluate_bone_worlds(
        &self,
        layers: &[(i32, f32, f32, f32)],
        time: f32,
    ) -> Vec<Mat4> {
        let layered: Vec<(i32, f32, f32, f32, bool)> = layers
            .iter()
            .map(|&(id, rate, blend, off)| (id, rate, blend, off, true))
            .collect();
        self.evaluate_bone_worlds_layered(&layered, time)
    }

    /// Evaluate world-space bone matrices for animation layers `(clip_id, rate, blend, time_offset, additive)` at `time`.
    pub fn evaluate_bone_worlds_layered(
        &self,
        layers: &[(i32, f32, f32, f32, bool)],
        time: f32,
    ) -> Vec<Mat4> {
        let n = self.bones.len();
        if n == 0 {
            return Vec::new();
        }

        // Use `default_local_poses` (assembled character rest pose) when present; fall back to bind pose.
        let rest_trs: Vec<BoneTrs> = self
            .default_local_poses
            .as_ref()
            .filter(|poses| poses.len() == n)
            .map(|poses| poses.iter().copied().map(BoneTrs::from_mat4).collect())
            .unwrap_or_else(|| self.bones.iter().map(|b| b.bind_trs).collect());
        let mut trs = rest_trs.clone();

        for &(clip_id, rate, blend, time_offset, additive) in layers {
            if blend.abs() < 1e-6 {
                continue;
            }
            let Some(clip) = self.find_clip_by_id(clip_id) else {
                continue;
            };
            let local_time = time * rate + time_offset;
            for b_idx in 0..n {
                let Some(sampled) = clip.sample_bone(b_idx, local_time) else {
                    continue;
                };
                if additive {
                    let base = rest_trs[b_idx];
                    trs[b_idx].pos += (sampled.pos - base.pos) * blend;
                    trs[b_idx].rot.x += shortest_angle_delta(base.rot.x, sampled.rot.x) * blend;
                    trs[b_idx].rot.y += shortest_angle_delta(base.rot.y, sampled.rot.y) * blend;
                    trs[b_idx].rot.z += shortest_angle_delta(base.rot.z, sampled.rot.z) * blend;
                    trs[b_idx].scale += (sampled.scale - base.scale) * blend;
                } else {
                    trs[b_idx] = BoneTrs::lerp(trs[b_idx], sampled, blend.clamp(0.0, 1.0));
                }
            }
        }

        let locals: Vec<Mat4> = trs.iter().map(|t| t.to_mat4()).collect();
        compute_world_matrices(&self.bones, &locals)
    }

    /// Evaluates active blend-channel curves (`MDLA extra_tracks`) across animation layers.
    /// Each layer tuple is `(clip_index, local_time_sec, weight)`.
    pub fn evaluate_blend_weights(&self, anim_layers: &[(usize, f32, f32)]) -> Vec<f32> {
        let max_channels = self
            .clips
            .iter()
            .map(|c| c.extra_tracks.len())
            .max()
            .unwrap_or(0);
        if max_channels == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; max_channels];
        for &(clip_idx, local_time, weight) in anim_layers {
            let w = weight.clamp(0.0, 1.0);
            if w <= 1e-5 {
                continue;
            }
            let Some(clip) = self.clips.get(clip_idx) else {
                continue;
            };
            for (ch_idx, track) in clip.extra_tracks.iter().enumerate() {
                if let Some(sample) = clip.sample_scalar_track(track, local_time) {
                    out[ch_idx] += (sample - out[ch_idx]) * w;
                }
            }
        }
        out
    }

    /// Evaluates per-bone alpha weights (`MDLA0006 alpha_tracks`) across animation layers.
    /// Each layer tuple is `(clip_index, local_time_sec, weight)`. Returns `bones.len()` floats clamped to `[0, 1]`.
    pub fn evaluate_bone_alphas(&self, anim_layers: &[(usize, f32, f32)]) -> Vec<f32> {
        let n = self.bones.len();
        let mut out = vec![1.0f32; n];
        if n == 0 {
            return out;
        }
        for &(clip_idx, local_time, weight) in anim_layers {
            let w = weight.clamp(0.0, 1.0);
            if w <= 1e-5 {
                continue;
            }
            let Some(clip) = self.clips.get(clip_idx) else {
                continue;
            };
            let limit = n.min(clip.alpha_tracks.len());
            for bi in 0..limit {
                if let Some(sample) = clip.sample_scalar_track(&clip.alpha_tracks[bi], local_time) {
                    let s = sample.clamp(0.0, 1.0);
                    out[bi] = (out[bi] + (s - out[bi]) * w).clamp(0.0, 1.0);
                }
            }
        }
        out
    }

    /// Evaluate GPU skinning matrices (`world[b] * bind_inverse[b]`) for all bones.
    pub fn evaluate_skin_matrices(
        &self,
        layers: &[(i32, f32, f32, f32)],
        time: f32,
    ) -> Vec<Mat4> {
        let worlds = self.evaluate_bone_worlds(layers, time);
        worlds
            .into_iter()
            .zip(self.bones.iter())
            .map(|(w, b)| w * b.bind_inverse)
            .collect()
    }
}

/// Block between the index buffer and `MDLS`: optional sheet positions, the part table and
/// (`MDLV0023`) the clipping masks.
fn parse_parts(r: &mut MdlReader, version: u32) -> Result<(Vec<PuppetPart>, Vec<PuppetClipMask>)> {
    if r.read_u8()? != 0 {
        let _unk = r.read_u32()?;
        let sheet_bytes = r.read_u32()? as usize;
        r.read_bytes(sheet_bytes)?;
    }
    if r.read_u8()? == 0 {
        return Ok(Default::default());
    }
    let part_bytes = r.read_u32()? as usize;
    let mut table = MdlReader::new(r.read_bytes(part_bytes)?, 0);
    let mut parts = Vec::with_capacity(part_bytes / 16);
    for _ in 0..part_bytes / 16 {
        let _id = table.read_u32()?;
        let _unk = table.read_u32()?;
        parts.push(PuppetPart {
            first_index: table.read_u32()?,
            index_count: table.read_u32()?,
        });
    }

    let mut clip_masks = Vec::new();
    if version >= 23 {
        for _ in 0..r.read_u32()? {
            let _id = r.read_u32()?;
            let _unk = r.read_u32()?;
            let mask = r.read_cstring()?;
            let _unk = r.read_u32()?;
            let mut read_list = || -> Result<Vec<u32>> {
                let n = r.read_u32()?;
                (0..n).map(|_| r.read_u32()).collect()
            };
            let targets = read_list()?;
            let sources = read_list()?;
            clip_masks.push(PuppetClipMask { mask, targets, sources });
        }
    }
    Ok((parts, clip_masks))
}

fn compute_world_matrices(bones: &[Bone], locals: &[Mat4]) -> Vec<Mat4> {
    let n = bones.len();
    let mut worlds = vec![Mat4::IDENTITY; n];
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = visiting (cycle guard), 2 = done

    fn resolve(
        idx: usize,
        bones: &[Bone],
        locals: &[Mat4],
        worlds: &mut [Mat4],
        state: &mut [u8],
    ) -> Mat4 {
        if state[idx] == 2 {
            return worlds[idx];
        }
        if state[idx] == 1 {
            return locals[idx];
        }
        state[idx] = 1;
        let parent = bones[idx].parent;
        let w = if parent >= 0 && (parent as usize) < bones.len() {
            let pw = resolve(parent as usize, bones, locals, worlds, state);
            pw * locals[idx]
        } else {
            locals[idx]
        };
        worlds[idx] = w;
        state[idx] = 2;
        w
    }

    for i in 0..n {
        resolve(i, bones, locals, &mut worlds, &mut state);
    }
    worlds
}

fn parse_mdls(chunk: &[u8]) -> Result<(Vec<Bone>, u16, Option<Vec<Mat4>>)> {
    let mut r = MdlReader::new(chunk, 0);
    let num_bones = r.read_u32()? as usize;
    let mut bones = Vec::with_capacity(num_bones.min(1024));
    let mut locals = Vec::with_capacity(num_bones.min(1024));

    for bi in 0..num_bones {
        let name = r.read_cstring()?;
        let flags = r.read_u32()?;
        let parent = r.read_i32()?;
        let mat_byte_len = r.read_u32()?;
        if mat_byte_len != 64 {
            bail!("unexpected bone[{bi}] matrix byte length {mat_byte_len} (expected 64)");
        }
        let local_bind = r.read_mat4()?;
        let sim_json = r.read_cstring()?;
        let bind_trs = BoneTrs::from_mat4(local_bind);
        locals.push(local_bind);
        bones.push(Bone {
            name,
            flags,
            parent,
            local_bind,
            bind_trs,
            bind_world: Mat4::IDENTITY,
            bind_inverse: Mat4::IDENTITY,
            sim_json,
        });
    }

    let num_extra_constraints = if r.pos + 2 <= chunk.len() {
        r.read_u16()?
    } else {
        0
    };

    // Optional `MDLS0002` assembled default local poses: `has_default_pose: u8` followed by `num_bones` Mat4s.
    let mut default_local_poses = None;
    if r.pos < chunk.len() {
        let has_default_pose = r.read_u8()?;
        let needed = num_bones.saturating_mul(64);
        if has_default_pose != 0 && r.pos + needed <= chunk.len() {
            let mut poses = Vec::with_capacity(num_bones);
            for _ in 0..num_bones {
                poses.push(r.read_mat4()?);
            }
            default_local_poses = Some(poses);
        }
    }

    let worlds = compute_world_matrices(&bones, &locals);
    for (b, w) in bones.iter_mut().zip(worlds.into_iter()) {
        b.bind_world = w;
        b.bind_inverse = w.inverse();
    }

    Ok((bones, num_extra_constraints, default_local_poses))
}

fn parse_mdat(chunk: &[u8]) -> Result<Vec<PuppetAttachment>> {
    let mut r = MdlReader::new(chunk, 0);
    let count = r.read_u16()? as usize;
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let bone_index = r.read_u16()?;
        let name = r.read_cstring()?;
        let local_mat = r.read_mat4()?;
        out.push(PuppetAttachment {
            bone_index,
            name,
            local_mat,
        });
    }
    Ok(out)
}

fn parse_mdla(chunk: &[u8], ver: u32) -> Result<Vec<PuppetClip>> {
    let mut r = MdlReader::new(chunk, 0);
    let num_anims = r.read_u32()? as usize;
    let mut clips = Vec::with_capacity(num_anims.min(256));

    for _ in 0..num_anims {
        let id = r.read_u32()?;
        let _unk0 = r.read_u32()?;
        let name = r.read_cstring()?;
        let mode_str = r.read_cstring()?;
        let mode = ClipMode::from_str(&mode_str);
        let fps = r.read_f32()?;
        let length = r.read_u32()?;
        let _unk1 = r.read_u32()?;
        let num_bones = r.read_u32()?;
        if num_bones > 4096 {
            bail!(
                "MDLA v{ver} anim `{name}` (id={id}) has suspicious num_bones={num_bones} at pos={} (chunk len={})",
                r.pos,
                chunk.len()
            );
        }

        let kf_count = (length as usize)
            .checked_add(1)
            .context("MDLA keyframe count overflow")?;
        let expected_track_bytes = kf_count
            .checked_mul(36)
            .context("MDLA track byte length overflow")?;

        // Read all TRS tracks (supports num_bones + num_extra_constraints)
        let mut tracks = Vec::with_capacity((num_bones as usize).min(1024));
        while r.pos + 8 <= chunk.len() {
            let saved = r.pos;
            let track_flags = r.read_u32()?;
            let track_byte_len = r.read_u32()? as usize;
            if track_flags == 0 && track_byte_len == expected_track_bytes {
                let tdata = r.read_bytes(track_byte_len)?;
                let mut tr = MdlReader::new(tdata, 0);
                let mut kfs = Vec::with_capacity(kf_count);
                for _ in 0..kf_count {
                    let pos = tr.read_vec3()?;
                    let rot = tr.read_vec3()?;
                    let scale = tr.read_vec3()?;
                    kfs.push(BoneTrs { pos, rot, scale });
                }
                tracks.push(kfs);
            } else {
                r.pos = saved;
                break;
            }
        }

        let mut extra_tracks = Vec::new();
        let mut alpha_tracks = Vec::new();
        match ver {
            3 => {
                let skip = 9usize.min(chunk.len().saturating_sub(r.pos));
                r.pos += skip;
            }
            4 => {
                let skip = 10usize.min(chunk.len().saturating_sub(r.pos));
                r.pos += skip;
            }
            5 => {
                if r.pos + 4 <= chunk.len() {
                    let extra_count = r.read_u32()? as usize;
                    let expected_extra_bytes = kf_count.saturating_mul(4);
                    if extra_count > 0 && extra_count <= 256 && r.pos + 8 <= chunk.len() {
                        let len_peek = u32::from_le_bytes([
                            chunk[r.pos + 4],
                            chunk[r.pos + 5],
                            chunk[r.pos + 6],
                            chunk[r.pos + 7],
                        ]) as usize;
                        if len_peek == expected_extra_bytes && r.pos + 8 + len_peek <= chunk.len() {
                            extra_tracks.reserve(extra_count);
                            for _ in 0..extra_count {
                                if r.pos + 8 > chunk.len() {
                                    break;
                                }
                                let _eunk = r.read_u32()?;
                                let byte_len = r.read_u32()? as usize;
                                if byte_len % 4 != 0 || r.pos + byte_len > chunk.len() {
                                    break;
                                }
                                let edata = r.read_bytes(byte_len)?;
                                let mut er = MdlReader::new(edata, 0);
                                let mut vals = Vec::with_capacity(byte_len / 4);
                                for _ in 0..(byte_len / 4) {
                                    vals.push(er.read_f32()?);
                                }
                                extra_tracks.push(vals);
                            }
                        }
                    }
                }
                // `MDLA0005` stores a 30-byte trailer at the end of every animation clip.
                let skip = 30usize.min(chunk.len().saturating_sub(r.pos));
                r.pos += skip;
            }
            v if v >= 6 => {
                if r.pos + 5 <= chunk.len() {
                    let event_or_extra_count = r.read_u32()? as usize;
                    // Heuristic: distinguish scalar extra tracks `(u32 unk, u32 byte_len, f32[])`
                    // from event records `(f32 frame, cstring name)`.
                    let expected_extra_bytes = kf_count.saturating_mul(4);
                    let looks_like_extra_tracks = event_or_extra_count > 0
                        && r.pos + 8 <= chunk.len()
                        && {
                            let len_peek = u32::from_le_bytes([
                                chunk[r.pos + 4],
                                chunk[r.pos + 5],
                                chunk[r.pos + 6],
                                chunk[r.pos + 7],
                            ]) as usize;
                            len_peek == expected_extra_bytes && r.pos + 8 + len_peek <= chunk.len()
                        };
                    if looks_like_extra_tracks {
                        extra_tracks.reserve(event_or_extra_count.min(256));
                        for _ in 0..event_or_extra_count {
                            if r.pos + 8 > chunk.len() {
                                break;
                            }
                            let _eunk = r.read_u32()?;
                            let byte_len = r.read_u32()? as usize;
                            if byte_len % 4 != 0 || r.pos + byte_len > chunk.len() {
                                break;
                            }
                            let edata = r.read_bytes(byte_len)?;
                            let mut er = MdlReader::new(edata, 0);
                            let mut vals = Vec::with_capacity(byte_len / 4);
                            for _ in 0..(byte_len / 4) {
                                vals.push(er.read_f32()?);
                            }
                            extra_tracks.push(vals);
                        }
                    } else {
                        for _ in 0..event_or_extra_count {
                            // Event records (frame: f32, name: cstring) if present
                            if r.pos + 5 > chunk.len() {
                                break;
                            }
                            let _frame = r.read_f32()?;
                            let _ev_name = r.read_cstring()?;
                        }
                    }
                    if r.pos < chunk.len() {
                        let has_alpha_track = r.read_u8()?;
                        if has_alpha_track == 1 {
                            let expected_alpha_bytes = kf_count
                                .checked_mul(4)
                                .context("MDLA alpha track size overflow")?;
                            while r.pos + 8 <= chunk.len() {
                                let saved = r.pos;
                                let tflags = r.read_u32()?;
                                let tlen = r.read_u32()? as usize;
                                if tflags == 0 && tlen == expected_alpha_bytes {
                                    let adata = r.read_bytes(tlen)?;
                                    let mut ar = MdlReader::new(adata, 0);
                                    let mut vals = Vec::with_capacity(kf_count);
                                    for _ in 0..kf_count {
                                        vals.push(ar.read_f32()?);
                                    }
                                    alpha_tracks.push(vals);
                                } else {
                                    r.pos = saved;
                                    break;
                                }
                            }
                        }
                    }
                    // MDLA0006 trailing sections (totals 30 bytes when both optional flags are 0):
                    // 1) has_morph (u8): if 1, u32 count followed by (u32 id, u32 kind, u32 len, [u8; len])
                    if r.pos < chunk.len() {
                        let has_morph = r.read_u8()?;
                        if has_morph == 1 && r.pos + 4 <= chunk.len() {
                            let morph_cnt = r.read_u32()? as usize;
                            for _ in 0..morph_cnt {
                                if r.pos + 12 > chunk.len() {
                                    break;
                                }
                                let _mid = r.read_u32()?;
                                let _mkind = r.read_u32()?;
                                let mlen = r.read_u32()? as usize;
                                let skip = mlen.min(chunk.len().saturating_sub(r.pos));
                                r.pos += skip;
                            }
                        }
                    }
                    // 2) 24-byte reserved header
                    r.pos += 24usize.min(chunk.len().saturating_sub(r.pos));
                    // 3) has_extra_tracks (u8): if 1, per-bone f32 tracks of length kf_count * 4
                    if r.pos < chunk.len() {
                        let has_extra = r.read_u8()?;
                        if has_extra == 1 {
                            let expected_extra_bytes = kf_count
                                .checked_mul(4)
                                .context("MDLA extra track size overflow")?;
                            while r.pos + 8 <= chunk.len() {
                                let saved = r.pos;
                                let tflags = r.read_u32()?;
                                let tlen = r.read_u32()? as usize;
                                if tflags == 0 && tlen == expected_extra_bytes {
                                    let edata = r.read_bytes(tlen)?;
                                    let mut er = MdlReader::new(edata, 0);
                                    let mut vals = Vec::with_capacity(kf_count);
                                    for _ in 0..kf_count {
                                        vals.push(er.read_f32()?);
                                    }
                                    if extra_tracks.is_empty() {
                                        extra_tracks.push(vals);
                                    }
                                } else {
                                    r.pos = saved;
                                    break;
                                }
                            }
                        }
                    }
                    // 4) 4-byte trailing u32
                    r.pos += 4usize.min(chunk.len().saturating_sub(r.pos));
                }
            }
            _ => {}
        }

        clips.push(PuppetClip {
            id,
            name,
            mode,
            fps,
            length,
            num_bones,
            tracks,
            extra_tracks,
            alpha_tracks,
        });
    }

    Ok(clips)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_part_table_and_clipping_masks() {
        let mut b: Vec<u8> = vec![0, 1];
        let words = |b: &mut Vec<u8>, w: &[u32]| b.extend(w.iter().flat_map(|v| v.to_le_bytes()));
        words(&mut b, &[32, 7, 0, 0, 6, 3, 0, 6, 9, 1, 42, 0]);
        b.extend(b"masks/eye\0");
        words(&mut b, &[0, 1, 1, 1, 0]);
        let (parts, masks) = parse_parts(&mut MdlReader::new(&b, 0), 23).unwrap();
        assert_eq!(parts[1], PuppetPart { first_index: 6, index_count: 9 });
        let expected = PuppetClipMask { mask: "masks/eye".into(), targets: vec![1], sources: vec![0] };
        assert_eq!(masks, [expected]);
    }
}
