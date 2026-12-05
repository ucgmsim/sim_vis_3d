//! Overlays rasterised offscreen with egui-wgpu (§15.1 pass 8): `svs_render::overlay::paint`
//! into an egui pass, tessellated and drawn over the scene target.

use svs_core::SceneInfo;
use svs_core::colour::Luts;
use svs_render::{COLOR_FORMAT, GpuContext, RenderTarget, overlay};
use svs_session::{Status, ViewState};

pub(crate) struct OverlayPass {
    ctx: egui::Context,
    renderer: egui_wgpu::Renderer,
}

impl OverlayPass {
    pub(crate) fn new(gpu: &GpuContext) -> Self {
        OverlayPass {
            ctx: egui::Context::default(),
            renderer: egui_wgpu::Renderer::new(
                &gpu.device,
                COLOR_FORMAT,
                egui_wgpu::RendererOptions::PREDICTABLE,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint(
        &mut self,
        gpu: &GpuContext,
        target: &RenderTarget,
        scene: &SceneInfo,
        luts: &Luts,
        state: &ViewState,
        status: &Status,
        flags: overlay::OverlayFlags,
        extras: &overlay::OverlayExtras,
    ) {
        let [w, h] = target.size;
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32));
        let raw = egui::RawInput { screen_rect: Some(rect), ..Default::default() };
        let mut out = self.ctx.run_ui(raw, |ui| {
            let painter = ui.ctx().layer_painter(egui::LayerId::background());
            overlay::paint_with(&painter, rect, scene, luts, state, status, flags, extras);
        });
        let prims = self.ctx.tessellate(out.shapes, 1.0);
        for (id, deltas) in &out.textures_delta.set {
            for delta in deltas {
                self.renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
            }
        }
        let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [w, h], pixels_per_point: 1.0 };
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let extra = self.renderer.update_buffers(&gpu.device, &gpu.queue, &mut enc, &prims, &sd);
        let view = target.color.create_view(&Default::default());
        {
            let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("svs overlays"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            self.renderer.render(&mut pass.forget_lifetime(), &prims, &sd);
        }
        gpu.queue.submit(extra.into_iter().chain([enc.finish()]));
        for id in &out.textures_delta.free {
            self.renderer.free_texture(id);
        }
        out.textures_delta.clear();
    }
}
