pub mod decoder;
pub mod gif;

pub use decoder::{DecodedFrame, DmaBufFrame, DmaBufPlane, HwBackend, VideoDecoder, VideoInfo, YuvFrame};
pub use gif::{AnimatedImage, ImageFrame};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn workshop_path(rel: &str) -> PathBuf {
        wpe_core::default_workshop_dir().join(rel)
    }

    #[test]
    fn decode_4k60_h264_vaapi_dmabuf() {
        let path = workshop_path("2720544275/Midnight_HeavySnow.mp4");
        assert!(path.exists(), "missing test video: {}", path.display());

        let mut dec = VideoDecoder::open_file(&path, true).expect("open H.264 4K60 video");
        let info = dec.info();
        assert_eq!(info.width, 3840);
        assert_eq!(info.height, 2160);
        assert!(info.fps > 50.0, "expected ~60fps, got {}", info.fps);
        assert!(info.hw_accel, "expected VA-API hardware decode to be active");
        assert_eq!(info.hw_backend, HwBackend::Vaapi);

        for i in 0..10 {
            let frame = dec
                .next_frame_dmabuf()
                .unwrap_or_else(|e| panic!("failed decoding H.264 frame {i}: {e}"));
            match frame {
                DecodedFrame::DmaBuf(dmabuf) => {
                    assert_eq!(dmabuf.width, 3840);
                    assert_eq!(dmabuf.height, 2160);
                    assert_ne!(dmabuf.fourcc, 0);
                    assert!(!dmabuf.fds.is_empty(), "frame {i}: expected non-empty DMABUF fds");
                    assert!(
                        !dmabuf.planes.is_empty(),
                        "frame {i}: expected non-empty DMABUF planes"
                    );
                    for (p_idx, plane) in dmabuf.planes.iter().enumerate() {
                        assert!(
                            plane.fd_index < dmabuf.fds.len(),
                            "frame {i} plane {p_idx}: fd_index out of bounds"
                        );
                        assert!(plane.stride >= dmabuf.width, "frame {i} plane {p_idx}: invalid stride {}", plane.stride);
                    }
                    assert!(dmabuf.duration_sec > 0.0);
                    if i == 0 {
                        eprintln!(
                            "H.264 4K60 DMABUF frame 0: {}x{} fourcc={} fds={} planes={:?} pts={:.4}s dur={:.4}s",
                            dmabuf.width,
                            dmabuf.height,
                            dmabuf.fourcc_str(),
                            dmabuf.fds.len(),
                            dmabuf.planes,
                            dmabuf.pts_sec,
                            dmabuf.duration_sec
                        );
                    }
                }
                DecodedFrame::Rgba { .. } => {
                    panic!("frame {i}: expected zero-copy DecodedFrame::DmaBuf, got CPU Rgba");
                }
            }
        }
    }

    #[test]
    fn decode_4k60_h264_vaapi_vpp_downscale_to_1440p() {
        let path = workshop_path("2720544275/Midnight_HeavySnow.mp4");
        assert!(path.exists(), "missing test video: {}", path.display());

        let mut dec = VideoDecoder::open_file(&path, true).expect("open H.264 4K60 video");
        let info = dec.info();
        assert_eq!(info.width, 3840);
        assert_eq!(info.height, 2160);
        assert!(info.hw_accel, "expected VA-API hardware decode to be active");

        dec.set_max_output_size(2560, 1440);

        let frame = dec
            .next_frame_dmabuf()
            .expect("decode downscaled DMABUF frame");
        match frame {
            DecodedFrame::DmaBuf(dmabuf) => {
                assert_eq!(dmabuf.width, 2560);
                assert_eq!(dmabuf.height, 1440);
                assert_eq!(dmabuf.fourcc_str(), "XR24");
                assert!(!dmabuf.fds.is_empty());
                assert!(!dmabuf.planes.is_empty());
                eprintln!(
                    "VPP downscaled DMABUF frame: {}x{} fourcc={} fds={} planes={:?}",
                    dmabuf.width,
                    dmabuf.height,
                    dmabuf.fourcc_str(),
                    dmabuf.fds.len(),
                    dmabuf.planes
                );
            }
            DecodedFrame::Rgba { .. } => {
                panic!("expected zero-copy DecodedFrame::DmaBuf, got CPU Rgba");
            }
        }
    }

    #[test]
    fn decode_4k60_hevc_vaapi_dmabuf() {
        let dir = workshop_path("3839308585");
        let mp4 = std::fs::read_dir(&dir)
            .expect("read HEVC workshop dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")))
            .expect("find HEVC mp4 in 3839308585");

        let mut dec = VideoDecoder::open_file(&mp4, true).expect("open HEVC 4K60 video");
        let info = dec.info();
        assert_eq!(info.width, 3840);
        assert_eq!(info.height, 2160);
        assert!(info.hw_accel, "expected VA-API hardware decode for HEVC");

        for i in 0..5 {
            let frame = dec
                .next_frame_dmabuf()
                .unwrap_or_else(|e| panic!("failed decoding HEVC frame {i}: {e}"));
            match frame {
                DecodedFrame::DmaBuf(dmabuf) => {
                    assert_eq!(dmabuf.width, 3840);
                    assert_eq!(dmabuf.height, 2160);
                    assert_ne!(dmabuf.fourcc, 0);
                    assert!(!dmabuf.fds.is_empty());
                    assert!(!dmabuf.planes.is_empty());
                    for plane in &dmabuf.planes {
                        assert!(plane.fd_index < dmabuf.fds.len());
                        assert!(plane.stride > 0);
                    }
                    if i == 0 {
                        eprintln!(
                            "HEVC 4K60 DMABUF frame 0: {}x{} codec={} fourcc={} fds={} planes={:?}",
                            dmabuf.width,
                            dmabuf.height,
                            info.codec_name,
                            dmabuf.fourcc_str(),
                            dmabuf.fds.len(),
                            dmabuf.planes
                        );
                    }
                }
                DecodedFrame::Rgba { .. } => {
                    panic!("HEVC frame {i}: expected DecodedFrame::DmaBuf, got Rgba");
                }
            }
        }
    }

    #[test]
    fn decode_real_video_rgba_non_black() {
        let path = workshop_path("2720544275/Midnight_HeavySnow.mp4");
        assert!(path.exists(), "missing test video: {}", path.display());

        let mut dec = VideoDecoder::open_file(&path, true).expect("open video for RGBA");
        let (w, h, rgba, pts_sec) = dec.next_frame_rgba().expect("decode RGBA frame");
        assert_eq!(w, 3840);
        assert_eq!(h, 2160);
        assert_eq!(rgba.len(), (w as usize) * (h as usize) * 4);
        assert!(pts_sec >= 0.0);

        let non_black_rgb_pixels = rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(
            non_black_rgb_pixels > 1000,
            "expected non-black video frame, got only {non_black_rgb_pixels} non-black pixels"
        );
    }

    #[test]
    fn decode_memory_mp4_vaapi() {
        let path = workshop_path("3405545079/files/Милая Мита Кадрирование.mp4");
        if !path.exists() {
            return;
        }
        let bytes = std::fs::read(&path).expect("read small mp4");
        let mut dec = VideoDecoder::open_memory(bytes, true).expect("open in-memory mp4");
        let info = dec.info();
        assert!(info.width > 0 && info.height > 0);

        let frame = dec.next_frame_dmabuf().expect("decode first in-memory frame");
        assert_eq!(frame.width(), info.width);
        assert_eq!(frame.height(), info.height);
        assert!(frame.is_dmabuf(), "expected VA-API DMABUF for in-memory MP4");
    }

    #[test]
    fn decode_preset_animated_gif() {
        let path = workshop_path("3286791690/files/1ogd6dfkfms91.gif");
        assert!(path.exists(), "missing test GIF: {}", path.display());

        let img = AnimatedImage::open(&path).expect("decode animated GIF");
        assert!(img.width > 0 && img.height > 0);
        assert!(
            img.is_animated(),
            "expected animated GIF with >1 frames, got {}",
            img.frames.len()
        );
        assert!(img.total_duration_sec() > 0.0);

        let expected_len = (img.width as usize) * (img.height as usize) * 4;
        for (i, frame) in img.frames.iter().enumerate() {
            assert_eq!(
                frame.rgba.len(),
                expected_len,
                "GIF frame {i} byte length mismatch"
            );
            assert!(frame.duration_sec > 0.0, "GIF frame {i} had non-positive duration");
        }

        // Verify non-empty pixels on first frame and wrap-around timing lookup.
        let non_zero = img.frames[0].rgba.iter().filter(|&&b| b != 0).count();
        assert!(non_zero > 0, "GIF frame 0 was completely zeroed");
        let looped = img.frame_at_time(img.total_duration_sec() + 0.01);
        assert_eq!(looped.rgba.len(), expected_len);

        eprintln!(
            "GIF decoded: {}x{}, {} frames, total_duration={:.3}s",
            img.width,
            img.height,
            img.frames.len(),
            img.total_duration_sec()
        );
    }

    #[test]
    fn decode_static_preview_jpeg() {
        let path = workshop_path("3839308585/preview.jpg");
        if !path.exists() {
            return;
        }
        let img = AnimatedImage::open(&path).expect("decode static JPEG");
        assert!(img.width > 0 && img.height > 0);
        assert!(!img.is_animated());
        assert_eq!(img.frames.len(), 1);
        assert_eq!(
            img.frames[0].rgba.len(),
            (img.width as usize) * (img.height as usize) * 4
        );
    }

    #[test]
    fn decode_software_rgba_downscale_to_720p() {
        let path = workshop_path("2720544275/Midnight_HeavySnow.mp4");
        if !path.exists() {
            return;
        }
        let mut dec = VideoDecoder::open_file(&path, false).expect("open software decoder");
        assert_eq!(dec.info().hw_backend, HwBackend::None);
        assert!(!dec.info().hw_accel);

        dec.set_max_output_size(1280, 720);
        let (w, h, rgba, pts) = dec.next_frame_rgba().expect("decode downscaled RGBA");
        assert_eq!(w, 1280);
        assert_eq!(h, 720);
        assert_eq!(rgba.len(), 1280 * 720 * 4);
        assert!(pts >= 0.0);

        let non_black = rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(non_black > 1000, "expected non-black downscaled frame");
    }
    #[test]
    fn plain_baseline_h264_decodes_in_hardware_like_in_software() {
        let path = workshop_path("3839018419/202611140029.mp4");
        if !path.exists() {
            return;
        }
        let mut hw = VideoDecoder::open_file(&path, true).expect("open with hardware");
        let mut sw = VideoDecoder::open_file(&path, false).expect("open in software");
        assert_eq!(hw.info().hw_backend, HwBackend::Vaapi);
        assert_eq!(sw.info().hw_backend, HwBackend::None);

        for _ in 0..5 {
            hw.advance().expect("hardware frame");
            sw.advance().expect("software frame");
        }
        let (hw, sw) = (hw.current_planes().unwrap(), sw.current_planes().unwrap());
        assert_eq!((hw.width, hw.height, hw.matrix, hw.full_range), (sw.width, sw.height, 709, false));
        let ((hw_luma, hw_stride), (sw_luma, sw_stride)) = (hw.planes[0], sw.planes[0]);
        for y in 0..hw.height as usize {
            let row = |luma: &[u8], stride: u32| luma[y * stride as usize..][..hw.width as usize].to_vec();
            assert!(row(hw_luma, hw_stride) == row(sw_luma, sw_stride), "luma row {y} differs");
        }
    }
}
