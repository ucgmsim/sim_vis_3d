//! WP-R0 acceptance: a headless wgpu device on Vulkan from a Rust process, through the
//! flake's runtime library arrangement (cargo's runner `nix/with-runtime`).
//!
//! `NL cargo test -p svs-render --test headless_device` must find llvmpipe; the default
//! shell must find the NVIDIA adapter. `SVS_EXPECT_ADAPTER=<substring>` makes the test
//! assert the adapter name.

use svs_render::{GpuContext, GpuOptions};

#[test]
fn headless_vulkan_device() {
    let gpu = GpuContext::headless(&GpuOptions::default()).expect("headless device");
    eprintln!("adapter: {:?}", gpu.info);
    if std::env::var_os("WGPU_BACKEND").is_none() {
        assert_eq!(gpu.info.backend.to_lowercase(), "vulkan");
    }
    if let Ok(want) = std::env::var("SVS_EXPECT_ADAPTER") {
        assert!(gpu.info.adapter.contains(&want), "adapter {:?} lacks {want:?}", gpu.info.adapter);
    }
    // A round trip through the queue: clear a small texture and read one pixel back.
    let size = wgpu::Extent3d { width: 64, height: 4, depth_or_array_layers: 1 };
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("probe"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: svs_render::COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: 256 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let view = tex.create_view(&Default::default());
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 1.0, g: 0.0, b: 0.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(4),
            },
        },
        size,
    );
    gpu.queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = slice.get_mapped_range().expect("mapped");
    assert_eq!(&data[..4], &[255, 0, 0, 255]);
}
