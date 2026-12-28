// Main editor view: menu bar, tool bar, outliner, viewport, inspector,
// bottom console/assets panel and status bar.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use gpui::prelude::*;
use gpui::{
    actions, canvas, div, fill, img, point, px, size, Bounds, Context, Div, FocusHandle,
    FontWeight, ImageSource, KeyDownEvent, MouseButton, MouseMoveEvent, ObjectFit, Render,
    SharedString, Window,
};

use crate::engine::Engine;
use crate::scene::{self, NodeKind, OutlinerNode};
use crate::theme::{self, c};

actions!(vkengine_editor, [TogglePlay]);

/// Default project script: a Unity-style component attached to Cube 1.
pub const DEFAULT_SCRIPT: &str = r#" -- Spin.lua  —  attached to Cube 1
-- Unity-style lifecycle: Start() runs once on attach, Update(dt) every frame.
-- `this` is the object this script is attached to.

local angle = 0.0
local speed = 1.2

function Start()
    print("Spin.lua started on " .. this.name)
end

function Update(dt)
    angle = angle + dt * speed
    this.set_rotation(angle * 0.35, angle, angle * 0.15)
end
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    Low,
    Medium,
    High,
}

impl Quality {
    pub fn label(self) -> &'static str {
        match self {
            Quality::Low => "Low",
            Quality::Medium => "Medium",
            Quality::High => "High",
        }
    }

    pub fn detail(self) -> &'static str {
        match self {
            Quality::Low => "854×480 · 1 bounce · screen-space",
            Quality::Medium => "960×540 · 2 bounces · hybrid RT",
            Quality::High => "1280×720 · 8 bounces · hybrid RT",
        }
    }

    pub fn index(self) -> i32 {
        match self {
            Quality::Low => 0,
            Quality::Medium => 1,
            Quality::High => 2,
        }
    }

    pub fn default_rt(self) -> bool {
        !matches!(self, Quality::Low)
    }

    pub fn default_bounces(self) -> i32 {
        match self {
            Quality::Low => 1,
            Quality::Medium => 2,
            Quality::High => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayState {
    Stopped,
    Playing,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    Select,
    Move,
    Rotate,
    Scale,
}

impl Tool {
    fn label(self) -> &'static str {
        match self {
            Tool::Select => "Select",
            Tool::Move => "Move",
            Tool::Rotate => "Rotate",
            Tool::Scale => "Scale",
        }
    }
}

#[derive(Clone)]
struct MeshDesc {
    node_id: usize,
    name: String,
    scale: (f32, f32, f32),
    pos: (f32, f32, f32),
    script: Option<String>,
    albedo: u32,
    metallic: f32,
    roughness: f32,
    emission: u32,
}

const ALBEDO_SWATCHES: [u32; 12] = [
    0xE67A14, 0xF2C14E, 0xD94F3D, 0x33A64D, 0x2BB5A0, 0x2673D9,
    0x7A5CD6, 0xB34099, 0xE8E8E8, 0x8A8F98, 0x4A4F57, 0x1C1E22,
];
const MATERIAL_PALETTE: [u32; 4] = [0xE67A14, 0x2673D9, 0x33A64D, 0xB34099];

fn hex_rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xff) as f32 / 255.0,
        ((hex >> 8) & 0xff) as f32 / 255.0,
        (hex & 0xff) as f32 / 255.0,
    ]
}

fn hex_emission(hex: u32) -> [f32; 3] {
    if hex == 0 {
        [0.0, 0.0, 0.0]
    } else {
        let c = hex_rgb(hex);
        [c[0] * 2.5, c[1] * 2.5, c[2] * 2.5]
    }
}

fn default_material(index: usize) -> (u32, f32, f32, u32) {
    (MATERIAL_PALETTE[index % MATERIAL_PALETTE.len()], 0.25, 0.35, 0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    Inspector,
    Materials,
    RenderLab,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragTarget {
    Camera,
    Light,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomTab {
    Script,
    Console,
    Assets,
}

#[derive(Clone, Copy)]
pub enum LogLevel {
    Info,
    Ok,
    Warn,
    Cmd,
}

struct LogLine {
    level: LogLevel,
    text: String,
}

pub struct Editor {
    nodes: Vec<OutlinerNode>,
    selected: usize,
    next_id: usize,
    quality: Quality,
    play: PlayState,
    tool: Tool,
    bottom_tab: BottomTab,
    logs: Vec<LogLine>,
    focus: FocusHandle,
    engine: Option<Engine>,
    frame: Option<Arc<gpui::RenderImage>>,
    engine_frames: u64,
    script_text: String,
    script_cursor: usize,
    script_focus: FocusHandle,
    script_status: String,
    cube_slot: Option<i32>,
    next_mesh: usize,
    mesh_slots: Vec<(String, i32)>,
    scene_objects: Vec<MeshDesc>,
    right_tab: RightTab,
    selected_material: usize,
    script_attached: bool,
    // Render lab overrides.
    rl_bounces: i32,
    rl_rt_fallbacks: bool,
    rl_exposure: f32,
    rl_light: f32,
    // Gizmo / orbit state mirrored from the engine camera.
    cam_yaw: f32,
    cam_pitch: f32,
    cam_dist: f32,
    light_pos: [f32; 3],
    light_dirty: bool,
    orbit_yaw_delta: f32,
    orbit_pitch_delta: f32,
    orbit_dist_scale: f32,
    drag: Option<DragTarget>,
    drag_last: (f32, f32),
    viewport_bounds: Rc<Cell<Bounds<gpui::Pixels>>>,
}

impl Editor {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        let script_focus = cx.focus_handle();
        window.focus(&focus, cx);
        let start_quality = match std::env::var("VKENGINE_QUALITY").as_deref() {
            Ok("medium") => Quality::Medium,
            Ok("high") => Quality::High,
            _ => Quality::Low,
        };
        let mut editor = Self {
            nodes: scene::initial_scene(),
            selected: 2, // Cube 1
            next_id: 100,
            quality: start_quality,
            play: PlayState::Stopped,
            tool: Tool::Select,
            bottom_tab: BottomTab::Console,
            logs: Vec::new(),
            focus,
            engine: Engine::new(start_quality.index()),
            frame: None,
            engine_frames: 0,
            script_text: DEFAULT_SCRIPT.to_string(),
            script_cursor: DEFAULT_SCRIPT.len(),
            script_focus,
            script_status: "idle".into(),
            cube_slot: None,
            next_mesh: 1,
            mesh_slots: Vec::new(),
            scene_objects: Vec::new(),
            right_tab: RightTab::Inspector,
            selected_material: 0,
            script_attached: true,
            rl_bounces: 0,
            rl_rt_fallbacks: start_quality.default_rt(),
            rl_exposure: 1.1,
            rl_light: 1.0,
            cam_yaw: 0.616,
            cam_pitch: 0.320,
            cam_dist: 6.193,
            light_pos: [-2.2, 3.2, 1.8],
            light_dirty: false,
            orbit_yaw_delta: 0.0,
            orbit_pitch_delta: 0.0,
            orbit_dist_scale: 1.0,
            drag: None,
            drag_last: (0.0, 0.0),
            viewport_bounds: Rc::new(Cell::new(Bounds::default())),
        };
        match std::env::var("VKENGINE_TAB").unwrap_or_default().as_str() {
            "materials" => editor.right_tab = RightTab::Materials,
            "renderlab" => editor.right_tab = RightTab::RenderLab,
            "script" => editor.bottom_tab = BottomTab::Script,
            _ => {}
        }
        editor.log(LogLevel::Info, "vkengine editor started");
        editor.log(LogLevel::Info, "platform: GPUI · Wayland · wgpu");
        if editor.engine.is_some() {
            editor.log(LogLevel::Ok, "engine bridge attached (libvkengine_bridge.so)");
            editor.spawn_default_scene();
        } else {
            editor.log(LogLevel::Warn, "engine bridge not found — viewport placeholder");
        }
        editor.start_pump(cx);
        editor
    }

    fn spawn_default_scene(&mut self) {
        let (albedo, metallic, roughness, emission) = default_material(0);
        self.scene_objects.push(MeshDesc {
            node_id: 2,
            name: "Cube".into(),
            scale: (1.0, 1.0, 1.0),
            pos: (0.0, 0.9, 0.0),
            script: Some(self.script_text.clone()),
            albedo,
            metallic,
            roughness,
            emission,
        });
        self.rebuild_engine_scene();
    }

    fn apply_render_params_engine(&mut self) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_render_params(
                self.rl_bounces,
                self.rl_rt_fallbacks,
                self.rl_exposure,
                self.rl_light,
            );
        }
    }

    /// (Re)create all scene meshes, materials and attached scripts in the
    /// current engine instance. Called after startup and whenever the engine
    /// restarts (quality switch, mesh deletion, ...).
    fn rebuild_engine_scene(&mut self) {
        self.cube_slot = None;
        self.mesh_slots.clear();
        let mut attached = 0usize;
        let mut warnings: Vec<String> = Vec::new();
        let script_text = self.script_text.clone();
        let script_attached = self.script_attached;
        if let Some(engine) = self.engine.as_mut() {
            for (i, desc) in self.scene_objects.iter().enumerate() {
                let Some(slot) = engine.add_mesh(&desc.name, desc.scale, desc.pos) else {
                    let err = engine.last_error();
                    warnings.push(format!("mesh '{}' failed: {err}", desc.name));
                    continue;
                };
                self.mesh_slots.push((desc.name.clone(), slot));
                if i == 0 {
                    self.cube_slot = Some(slot);
                }
                engine.set_material(
                    slot,
                    hex_rgb(desc.albedo),
                    desc.metallic,
                    desc.roughness,
                    hex_emission(desc.emission),
                );
                if desc.script.is_some() && (i != 0 || script_attached) {
                    let src = if i == 0 {
                        script_text.as_str()
                    } else {
                        desc.script.as_deref().unwrap_or("")
                    };
                    if engine.attach_script(slot, src) {
                        attached += 1;
                    } else {
                        let err = engine.last_error();
                        warnings.push(format!("lua '{}': {err}", desc.name));
                    }
                }
            }
        }
        for w in warnings {
            self.log(LogLevel::Warn, w);
        }
        if attached > 0 {
            self.script_status = "running".into();
        }
        self.apply_render_params_engine();
        if !self.scene_objects.is_empty() {
            self.log(
                LogLevel::Ok,
                format!(
                    "scene restored: {} mesh(es), {} script(s)",
                    self.mesh_slots.len(),
                    attached
                ),
            );
        }
    }

    fn spawn_mesh(&mut self, ramp: bool, cx: &mut Context<Self>) {
        let idx = self.next_mesh;
        let (name, scale, pos) = if ramp {
            (
                format!("Ramp {idx}"),
                (2.0, 0.2, 1.5),
                (1.8 + (idx as f32 % 2.0) * 1.4, 0.1, 1.4),
            )
        } else {
            (
                format!("Cube {idx}"),
                (1.0, 1.0, 1.0),
                (
                    -1.6 + (idx as f32 % 3.0) * 1.3,
                    0.5 + 0.3 * ((idx / 3) as f32),
                    1.3,
                ),
            )
        };
        let node_id = self.next_id;
        self.next_id += 1;
        let (albedo, metallic, roughness, emission) = default_material(self.scene_objects.len());
        self.scene_objects.push(MeshDesc {
            node_id,
            name: name.clone(),
            scale,
            pos,
            script: None,
            albedo,
            metallic,
            roughness,
            emission,
        });
        self.next_mesh += 1;
        self.nodes.push(OutlinerNode {
            id: node_id,
            name: name.clone(),
            kind: NodeKind::Mesh,
            depth: 1,
            children: 0,
        });
        let mut msg = None;
        if let Some(engine) = self.engine.as_mut() {
            if let Some(slot) = engine.add_mesh(&name, scale, pos) {
                engine.set_material(
                    slot,
                    hex_rgb(albedo),
                    metallic,
                    roughness,
                    hex_emission(emission),
                );
                self.mesh_slots.push((name.clone(), slot));
                msg = Some((true, format!("created mesh '{name}' (slot {slot})")));
            } else {
                let err = engine.last_error();
                msg = Some((false, format!("mesh creation failed: {err}")));
            }
        }
        if let Some((ok, text)) = msg {
            self.log(if ok { LogLevel::Ok } else { LogLevel::Warn }, text);
        }
        cx.notify();
    }

    fn delete_mesh_by_node(&mut self, node_id: usize, cx: &mut Context<Self>) {
        let Some(idx) = self.scene_objects.iter().position(|m| m.node_id == node_id) else {
            return;
        };
        let name = self.scene_objects[idx].name.clone();
        self.scene_objects.remove(idx);
        self.nodes.retain(|n| n.id != node_id);
        if self.selected_material >= self.scene_objects.len() {
            self.selected_material = 0;
        }
        if self.selected == node_id {
            self.selected = 0;
        }
        if let Some(engine) = self.engine.as_mut() {
            engine.scene_reset();
        }
        self.rebuild_engine_scene();
        self.log(LogLevel::Cmd, format!("deleted mesh '{name}'"));
        cx.notify();
    }

    fn update_selected_material(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut MeshDesc)) {
        let idx = self.selected_material;
        let Some(desc) = self.scene_objects.get_mut(idx) else {
            return;
        };
        f(desc);
        let name = desc.name.clone();
        let (albedo, metallic, roughness, emission) =
            (desc.albedo, desc.metallic, desc.roughness, desc.emission);
        let slot = self.mesh_slots.get(idx).map(|(_, s)| *s);
        if let (Some(engine), Some(slot)) = (self.engine.as_mut(), slot) {
            engine.set_material(
                slot,
                hex_rgb(albedo),
                metallic,
                roughness,
                hex_emission(emission),
            );
        }
        self.log(LogLevel::Cmd, format!("material '{name}' updated"));
        cx.notify();
    }

    fn set_script_attached(&mut self, attached: bool, cx: &mut Context<Self>) {
        if self.script_attached == attached {
            return;
        }
        self.script_attached = attached;
        if let Some(slot) = self.cube_slot {
            let text = self.script_text.clone();
            if let Some(engine) = self.engine.as_mut() {
                if attached {
                    if engine.attach_script(slot, &text) {
                        self.script_status = "running".into();
                        self.log(LogLevel::Ok, "Spin.lua attached to Cube 1");
                    } else {
                        let err = engine.last_error();
                        self.script_status = "error".into();
                        self.log(LogLevel::Warn, format!("lua: {err}"));
                    }
                } else {
                    engine.detach_script(slot);
                    self.script_status = "detached".into();
                    self.log(LogLevel::Cmd, "Spin.lua detached from Cube 1");
                }
            }
        }
        cx.notify();
    }

    fn set_render_lab(&mut self, key: &'static str, value: f32, cx: &mut Context<Self>) {
        match key {
            "bounces" => self.rl_bounces = value as i32,
            "rt" => self.rl_rt_fallbacks = value > 0.5,
            "exposure" => self.rl_exposure = value.max(0.1),
            "light" => self.rl_light = value.max(0.05),
            _ => {}
        }
        self.apply_render_params_engine();
        self.log(LogLevel::Cmd, format!("render lab · {key} = {value}"));
        cx.notify();
    }

    fn reset_render_lab(&mut self, cx: &mut Context<Self>) {
        self.rl_bounces = 0;
        self.rl_rt_fallbacks = self.quality.default_rt();
        self.rl_exposure = 1.1;
        self.rl_light = 1.0;
        self.apply_render_params_engine();
        if let Some(engine) = self.engine.as_mut() {
            engine.reset_accumulation();
        }
        self.log(LogLevel::Cmd, "render settings reset");
        cx.notify();
    }

    fn apply_script(&mut self, cx: &mut Context<Self>) {
        let Some(slot) = self.cube_slot else {
            return;
        };
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let text = self.script_text.clone();
        if engine.attach_script(slot, &text) {
            self.script_attached = true;
            self.script_status = "running".into();
            self.log(LogLevel::Ok, "Spin.lua applied to Cube 1");
        } else {
            let err = engine.last_error();
            self.script_status = "error".into();
            self.log(LogLevel::Warn, format!("lua: {err}"));
        }
        cx.notify();
    }

    fn on_script_key(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let ks = &event.keystroke;
        if ks.modifiers.control || ks.modifiers.platform {
            if ks.key == "enter" {
                self.apply_script(cx);
            }
            return;
        }
        if ks.modifiers.alt {
            return;
        }
        match ks.key.as_str() {
            "backspace" => {
                if self.script_cursor > 0 {
                    let mut c = self.script_cursor - 1;
                    while c > 0 && !self.script_text.is_char_boundary(c) {
                        c -= 1;
                    }
                    self.script_text.remove(c);
                    self.script_cursor = c;
                }
            }
            "enter" => {
                self.script_text.insert(self.script_cursor, '\n');
                self.script_cursor += 1;
            }
            "space" => {
                self.script_text.insert(self.script_cursor, ' ');
                self.script_cursor += 1;
            }
            "tab" => {
                self.script_text.insert_str(self.script_cursor, "    ");
                self.script_cursor += 4;
            }
            "left" => {
                if self.script_cursor > 0 {
                    let mut c = self.script_cursor - 1;
                    while c > 0 && !self.script_text.is_char_boundary(c) {
                        c -= 1;
                    }
                    self.script_cursor = c;
                }
            }
            "right" => {
                if self.script_cursor < self.script_text.len() {
                    let mut c = self.script_cursor + 1;
                    while c < self.script_text.len() && !self.script_text.is_char_boundary(c) {
                        c += 1;
                    }
                    self.script_cursor = c;
                }
            }
            _ => {
                if let Some(ch) = ks.key_char.as_ref() {
                    if !ch.is_empty() && !ch.chars().any(|c| c.is_control()) {
                        self.script_text.insert_str(self.script_cursor, ch);
                        self.script_cursor += ch.len();
                    }
                }
            }
        }
        cx.notify();
    }

    fn render_script_editor(&self, cx: &mut Context<Self>) -> Div {
        let lines: Vec<String> = {
            let raw: Vec<&str> = self.script_text.split('\n').collect();
            let mut line_start = 0usize;
            let mut cur_line = raw.len().saturating_sub(1);
            for (i, line) in raw.iter().enumerate() {
                let end = line_start + line.len();
                if self.script_cursor <= end || i == raw.len() - 1 {
                    cur_line = i;
                    break;
                }
                line_start = end + 1;
            }
            let mut col = self
                .script_cursor
                .saturating_sub(line_start)
                .min(raw[cur_line].len());
            while col > 0 && !raw[cur_line].is_char_boundary(col) {
                col -= 1;
            }
            raw.iter()
                .enumerate()
                .map(|(i, line)| {
                    if i == cur_line {
                        format!("{}{}{}", &line[..col], "▌", &line[col..])
                    } else {
                        line.to_string()
                    }
                })
                .collect()
        };

        let header = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .px_3()
            .py_1()
            .bg(c(theme::BG_PANEL))
            .border_b_1()
            .border_color(c(theme::BORDER))
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(c(theme::TEXT_DIM))
                    .child(SharedString::from(format!(
                        "Spin.lua  →  Cube 1   ·   {}   ·   ctrl+enter applies",
                        self.script_status
                    ))),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(Self::ui_button(
                        "script-toggle",
                        if self.script_attached { "Detach" } else { "Attach" },
                        self.script_attached,
                        theme::ACCENT,
                        cx.listener(|this, _ev, _window, cx| {
                            let next = !this.script_attached;
                            this.set_script_attached(next, cx);
                        }),
                    ))
                    .child(
                        div()
                            .id("script-apply")
                            .px_2()
                            .py_1()
                            .rounded_sm()
                            .cursor_pointer()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(c(theme::BG_APP))
                            .bg(c(theme::GREEN))
                            .hover(|s| s.bg(c(theme::ACCENT)))
                            .child("Apply Script")
                            .on_click(cx.listener(|this, _ev, _window, cx| this.apply_script(cx))),
                    ),
            );

        let mut editor_box = div()
            .id("script-editor")
            .track_focus(&self.script_focus)
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .bg(c(theme::BG_INPUT))
            .px_2()
            .py_2()
            .font_family("DejaVu Sans Mono")
            .on_key_down(cx.listener(Self::on_script_key))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _ev, window, cx| {
                    window.focus(&this.script_focus, cx);
                    cx.notify();
                }),
            );
        for (i, line) in lines.iter().enumerate() {
            editor_box = editor_box.child(
                div()
                    .flex()
                    .flex_row()
                    .gap_3()
                    .py(px(1.0))
                    .child(
                        div()
                            .w(px(24.0))
                            .text_size(px(11.5))
                            .text_color(c(theme::TEXT_FAINT))
                            .child(format!("{}", i + 1)),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(theme::TEXT))
                            .child(SharedString::from(line.clone())),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .child(header)
            .child(editor_box)
    }

    fn start_pump(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(33)).await;
                let alive = this.update(cx, |editor, cx| {
                    if editor.pump_engine() {
                        cx.notify();
                    }
                });
                if alive.is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    fn pump_engine(&mut self) -> bool {
        let play = self.play;
        let Some(engine) = self.engine.as_mut() else {
            return false;
        };
        let throttle = if play == PlayState::Playing { 1.0 } else { 0.0 };
        if self.light_dirty {
            engine.set_light(self.light_pos);
            self.light_dirty = false;
        }
        let yaw_delta = self.orbit_yaw_delta;
        let pitch_delta = self.orbit_pitch_delta;
        let dist_scale = self.orbit_dist_scale;
        self.orbit_yaw_delta = 0.0;
        self.orbit_pitch_delta = 0.0;
        self.orbit_dist_scale = 1.0;
        let Some((w, h, bytes)) =
            engine.step(1.0 / 30.0, throttle, 0.0, yaw_delta, pitch_delta, dist_scale)
        else {
            return false;
        };
        let Some(buffer) = image::RgbaImage::from_raw(w as u32, h as u32, bytes) else {
            return false;
        };
        let render = gpui::RenderImage::new(vec![image::Frame::new(buffer)]);
        self.frame = Some(Arc::new(render));
        if self.engine_frames == 0 {
            eprintln!("editor: first engine frame {w}x{h}");
            self.log(LogLevel::Ok, format!("engine streaming {w}×{h} frames"));
        }
        self.engine_frames += 1;
        true
    }

    fn log(&mut self, level: LogLevel, text: impl Into<String>) {
        self.logs.push(LogLine { level, text: text.into() });
        if self.logs.len() > 200 {
            let excess = self.logs.len() - 200;
            self.logs.drain(..excess);
        }
    }

    fn select(&mut self, id: usize, cx: &mut Context<Self>) {
        if let Some(node) = self.nodes.iter().find(|n| n.id == id) {
            if self.selected != id {
                self.selected = id;
                self.log(LogLevel::Cmd, format!("select {}", node.name));
                cx.notify();
            }
        }
    }

    fn set_quality(&mut self, quality: Quality, cx: &mut Context<Self>) {
        if self.quality != quality {
            self.quality = quality;
            self.log(LogLevel::Cmd, format!("quality = {} ({})", quality.label(), quality.detail()));
            self.engine = None;
            self.frame = None;
            self.rl_bounces = 0;
            self.rl_rt_fallbacks = quality.default_rt();
            self.rl_exposure = 1.1;
            self.rl_light = 1.0;
            self.engine = Engine::new(quality.index());
            if self.engine.is_some() {
                self.log(LogLevel::Ok, format!("engine restarted at {}", quality.label()));
                self.rebuild_engine_scene();
            }
            self.engine_frames = 0;
            cx.notify();
        }
    }

    fn set_play(&mut self, state: PlayState, cx: &mut Context<Self>) {
        let msg = match state {
            PlayState::Stopped => "playback stopped",
            PlayState::Playing => "playback started",
            PlayState::Paused => "playback paused",
        };
        if self.play != state {
            self.play = state;
            self.log(LogLevel::Ok, msg);
            cx.notify();
        }
    }

    fn toggle_play(&mut self, _: &TogglePlay, _window: &mut Window, cx: &mut Context<Self>) {
        let next = match self.play {
            PlayState::Playing => PlayState::Paused,
            PlayState::Stopped | PlayState::Paused => PlayState::Playing,
        };
        self.set_play(next, cx);
    }

    fn reset_camera(&mut self, cx: &mut Context<Self>) {
        self.log(LogLevel::Cmd, "camera reset to default orbit");
        cx.notify();
    }

    fn chip(label: &str) -> Div {
        div()
            .px_2()
            .py_1()
            .rounded_sm()
            .bg(c(theme::BG_INPUT))
            .border_1()
            .border_color(c(theme::BORDER))
            .text_size(px(10.5))
            .text_color(c(theme::TEXT_DIM))
            .child(SharedString::from(label.to_string()))
    }

    // ------------------------------------------------------------------ render

    fn render_menubar(&self) -> Div {
        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(34.0))
            .px_3()
            .bg(c(theme::BG_TOOLBAR))
            .border_b_1()
            .border_color(c(theme::BORDER))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_5()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .child(div().size(px(11.0)).rounded_sm().bg(c(theme::ACCENT)))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(c(theme::TEXT))
                                    .child("vkengine"),
                            )
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(c(theme::TEXT_FAINT))
                                    .child("editor"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap_4()
                            .text_size(px(12.0))
                            .text_color(c(theme::TEXT_DIM))
                            .child("File")
                            .child("Edit")
                            .child("View")
                            .child("Help"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .size(px(7.0))
                            .rounded_full()
                            .bg(c(if self.engine.is_some() { theme::GREEN } else { theme::YELLOW })),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(theme::TEXT_DIM))
                            .child(if let Some(engine) = self.engine.as_ref() {
                                format!("engine: attached · {}×{} · {} frames", engine.width, engine.height, self.engine_frames)
                            } else {
                                "engine: standalone · bridge not attached".to_string()
                            }),
                    ),
            )
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> Div {
        let mut row = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(42.0))
            .px_3()
            .bg(c(theme::BG_PANEL))
            .border_b_1()
            .border_color(c(theme::BORDER));

        // Left: tool + transport + quality controls.
        let mut left = div().flex().flex_row().items_center().gap_4();

        let mut tools = div().flex().flex_row().items_center().gap_1();
        for tool in [Tool::Select, Tool::Move, Tool::Rotate, Tool::Scale] {
            let active = self.tool == tool;
            let id = SharedString::from(format!("tool-{tool:?}"));
            tools = tools.child(
                div()
                    .id(id)
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(c(if active { theme::TEXT } else { theme::TEXT_DIM }))
                    .bg(c(if active { theme::ACCENT_MUTED } else { theme::BG_PANEL }))
                    .border_1()
                    .border_color(c(if active { theme::ACCENT } else { theme::BORDER }))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child(tool.label())
                    .on_click(cx.listener(move |this, _ev, _window, cx| {
                        if this.tool != tool {
                            this.tool = tool;
                            this.log(LogLevel::Info, format!("tool: {}", tool.label()));
                            cx.notify();
                        }
                    })),
            );
        }
        left = left.child(tools).child(Self::divider());

        let play_label = match self.play {
            PlayState::Stopped => "Play",
            PlayState::Playing => "Pause",
            PlayState::Paused => "Resume",
        };
        let play_active = self.play == PlayState::Playing;
        let mut transport = div().flex().flex_row().items_center().gap_1();
        transport = transport
            .child(
                div()
                    .id("transport-play")
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(c(if play_active { theme::BG_APP } else { theme::TEXT }))
                    .bg(c(if play_active { theme::GREEN } else { theme::ACCENT_MUTED }))
                    .border_1()
                    .border_color(c(if play_active { theme::GREEN } else { theme::ACCENT }))
                    .hover(|s| s.bg(c(if play_active { theme::GREEN } else { theme::BG_HOVER })))
                    .child(play_label)
                    .on_click(cx.listener(|this, _ev, _window, cx| {
                        let next = match this.play {
                            PlayState::Playing => PlayState::Paused,
                            PlayState::Stopped | PlayState::Paused => PlayState::Playing,
                        };
                        this.set_play(next, cx);
                    })),
            )
            .child(
                div()
                    .id("transport-stop")
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(c(if self.play == PlayState::Stopped {
                        theme::TEXT_FAINT
                    } else {
                        theme::TEXT_DIM
                    }))
                    .bg(c(theme::BG_PANEL))
                    .border_1()
                    .border_color(c(theme::BORDER))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child("Stop")
                    .on_click(cx.listener(|this, _ev, _window, cx| {
                        this.set_play(PlayState::Stopped, cx);
                    })),
            );
        left = left.child(transport).child(Self::divider());

        let mut quality_row = div().flex().flex_row().items_center().gap_1();
        for q in [Quality::Low, Quality::Medium, Quality::High] {
            let active = self.quality == q;
            let id = SharedString::from(format!("quality-{}", q.label()));
            quality_row = quality_row.child(
                div()
                    .id(id)
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(c(if active { theme::TEXT } else { theme::TEXT_DIM }))
                    .bg(c(if active { theme::ACCENT_MUTED } else { theme::BG_PANEL }))
                    .border_1()
                    .border_color(c(if active { theme::ACCENT } else { theme::BORDER }))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child(q.label())
                    .on_click(cx.listener(move |this, _ev, _window, cx| {
                        this.set_quality(q, cx);
                    })),
            );
        }
        left = left.child(quality_row);

        // Right: scene actions.
        let mut right = div().flex().flex_row().items_center().gap_2();
        right = right
            .child(
                div()
                    .id("action-add-cube")
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(c(theme::TEXT_DIM))
                    .bg(c(theme::BG_PANEL))
                    .border_1()
                    .border_color(c(theme::BORDER))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child("+ Cube")
                    .on_click(cx.listener(|this, _ev, _window, cx| this.spawn_mesh(false, cx))),
            )
            .child(
                div()
                    .id("action-add-ramp")
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(c(theme::TEXT_DIM))
                    .bg(c(theme::BG_PANEL))
                    .border_1()
                    .border_color(c(theme::BORDER))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child("+ Ramp")
                    .on_click(cx.listener(|this, _ev, _window, cx| this.spawn_mesh(true, cx))),
            )
            .child(
                div()
                    .id("action-reset-camera")
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(c(theme::TEXT_DIM))
                    .bg(c(theme::BG_PANEL))
                    .border_1()
                    .border_color(c(theme::BORDER))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child("Reset Camera")
                    .on_click(cx.listener(|this, _ev, _window, cx| this.reset_camera(cx))),
            );

        row = row.child(left).child(right);
        row
    }

    fn divider() -> Div {
        div().w(px(1.0)).h(px(18.0)).bg(c(theme::BORDER))
    }

    fn panel_header(title: &str, right_text: Option<String>) -> Div {
        let mut header = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(28.0))
            .px_3()
            .bg(c(theme::BG_PANEL_HEADER))
            .border_b_1()
            .border_color(c(theme::BORDER))
            .text_size(px(10.5))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(c(theme::TEXT_DIM))
            .child(SharedString::from(title.to_string()));
        if let Some(text) = right_text {
            header = header.child(
                div()
                    .text_size(px(10.5))
                    .font_weight(FontWeight::NORMAL)
                    .text_color(c(theme::TEXT_FAINT))
                    .child(SharedString::from(text)),
            );
        }
        header
    }

    fn render_outliner(&self, cx: &mut Context<Self>) -> Div {
        let mut list = div()
            .id("outliner-scroll")
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .py_1()
            .bg(c(theme::BG_PANEL));

        for node in &self.nodes {
            let node_id = node.id;
            let selected = node.id == self.selected;
            let indent = px(10.0 + node.depth as f32 * 12.0);
            let caret = if node.children > 0 { "▾" } else { "•" };
            let detail = if node.kind == NodeKind::Ramps || node.children > 0 {
                Some(format!("{}", node.children))
            } else {
                None
            };

            let mut row_div = div()
                .id(SharedString::from(format!("node-{node_id}")))
                .flex()
                .flex_row()
                .items_center()
                .gap_2()
                .pl(indent)
                .pr_2()
                .py_1()
                .cursor_pointer()
                .bg(c(if selected { theme::BG_SELECTED } else { theme::BG_PANEL }))
                .border_l_1()
                .border_color(c(if selected { theme::ACCENT } else { theme::BG_PANEL }))
                .hover(|s| s.bg(c(theme::BG_HOVER)))
                .child(
                    div()
                        .w(px(10.0))
                        .text_size(px(10.0))
                        .text_color(c(theme::TEXT_FAINT))
                        .child(caret),
                )
                .child(div().size(px(6.0)).rounded_sm().bg(c(node.kind.accent())))
                .child(
                    div()
                        .flex_1()
                        .truncate()
                        .text_size(px(12.0))
                        .text_color(c(if selected { theme::TEXT } else { theme::TEXT }))
                        .child(SharedString::from(node.name.clone())),
                )
                .on_click(cx.listener(move |this, _ev, _window, cx| this.select(node_id, cx)));

            if let Some(detail) = detail {
                row_div = row_div.child(
                    div()
                        .text_size(px(10.0))
                        .text_color(c(theme::TEXT_FAINT))
                        .child(SharedString::from(detail)),
                );
            }
            list = list.child(row_div);
        }

        div()
            .flex()
            .flex_col()
            .w(px(250.0))
            .h_full()
            .flex_none()
            .bg(c(theme::BG_PANEL))
            .border_r_1()
            .border_color(c(theme::BORDER))
            .child(Self::panel_header(
                "OUTLINER",
                Some(format!("{} nodes", self.nodes.len())),
            ))
            .child(list)
    }

    fn cam_eye(&self) -> [f32; 3] {
        let target = [0.0f32, 0.75, 0.0];
        let cp = self.cam_pitch.cos();
        let sp = self.cam_pitch.sin();
        [
            target[0] + self.cam_dist * cp * self.cam_yaw.sin(),
            target[1] + self.cam_dist * sp,
            target[2] + self.cam_dist * cp * self.cam_yaw.cos(),
        ]
    }

    /// Project a world point into viewport-local pixels.
    fn project_local(&self, world: [f32; 3]) -> Option<(f32, f32)> {
        let b = self.viewport_bounds.get();
        let w = b.size.width.as_f32();
        let h = b.size.height.as_f32();
        if w <= 4.0 || h <= 4.0 {
            return None;
        }
        let target = [0.0f32, 0.75, 0.0];
        let cam = self.cam_eye();
        let fwd = vnorm(vsub(target, cam));
        let right = vnorm(vcross(fwd, [0.0, 1.0, 0.0]));
        let up = vcross(right, fwd);
        let rel = vsub(world, cam);
        let z = vdot(rel, fwd);
        if z <= 0.05 {
            return None;
        }
        let f = 1.0 / (31.0f32.to_radians().tan());
        let aspect = w / h;
        let ndc_x = (vdot(rel, right) / z) * f / aspect;
        let ndc_y = (vdot(rel, up) / z) * f;
        let sx = (ndc_x * 0.5 + 0.5) * w;
        let sy = (1.0 - (ndc_y * 0.5 + 0.5)) * h;
        Some((sx, sy))
    }

    fn on_gizmo_down(&mut self, target: DragTarget, pos: (f32, f32), cx: &mut Context<Self>) {
        self.drag = Some(target);
        self.drag_last = pos;
        cx.notify();
    }

    fn on_viewport_mouse_move(&mut self, ev: &MouseMoveEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(target) = self.drag else {
            return;
        };
        if ev.pressed_button != Some(MouseButton::Left) {
            self.drag = None;
            return;
        }
        let x = ev.position.x.as_f32();
        let y = ev.position.y.as_f32();
        let dx = x - self.drag_last.0;
        let dy = y - self.drag_last.1;
        self.drag_last = (x, y);
        match target {
            DragTarget::Camera => {
                if ev.modifiers.shift {
                    let s = (1.0 + dy * 0.005).clamp(0.5, 2.0);
                    self.cam_dist = (self.cam_dist * s).clamp(1.5, 60.0);
                    self.orbit_dist_scale *= s;
                } else {
                    self.cam_yaw -= dx * 0.005;
                    self.cam_pitch = (self.cam_pitch + dy * 0.005).clamp(-0.15, 1.45);
                    self.orbit_yaw_delta += dx;
                    self.orbit_pitch_delta -= dy;
                }
            }
            DragTarget::Light => {
                let s = self.cam_dist * 0.004;
                let fwd = [-self.cam_yaw.sin(), 0.0, -self.cam_yaw.cos()];
                let right = [self.cam_yaw.cos(), 0.0, -self.cam_yaw.sin()];
                self.light_pos[0] += (right[0] * dx - fwd[0] * dy) * s;
                self.light_pos[2] += (right[2] * dx - fwd[2] * dy) * s;
                self.light_dirty = true;
            }
        }
        cx.notify();
    }

    fn on_viewport_mouse_up(&mut self, cx: &mut Context<Self>) {
        if self.drag.is_some() {
            self.drag = None;
            cx.notify();
        }
    }

    fn render_gizmos(&self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let bounds = self.viewport_bounds.get();
        let w = bounds.size.width.as_f32();
        let h = bounds.size.height.as_f32();
        let mut layer = div()
            .absolute()
            .inset_0()
            .on_mouse_move(cx.listener(Self::on_viewport_mouse_move))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _ev, _window, cx| this.on_viewport_mouse_up(cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _ev, _window, cx| this.on_viewport_mouse_up(cx)),
            );

        // Light gizmo: projected marker at the key light position.
        if w > 4.0 && h > 4.0 {
            if let Some((lx, ly)) = self.project_local(self.light_pos) {
                if lx > -20.0 && ly > -20.0 && lx < w + 20.0 && ly < h + 20.0 {
                    layer = layer.child(
                        div()
                            .id("gizmo-light")
                            .absolute()
                            .left(px(lx - 18.0))
                            .top(px(ly - 18.0))
                            .size(px(36.0))
                            .rounded_full()
                            .border_2()
                            .border_color(c(theme::YELLOW))
                            .bg(gpui::rgba(0xd2992240))
                            .cursor_move()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(
                                div()
                                    .text_size(px(9.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(c(theme::YELLOW))
                                    .child("L"),
                            )
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, ev: &gpui::MouseDownEvent, _window, cx| {
                                    this.on_gizmo_down(
                                        DragTarget::Light,
                                        (ev.position.x.as_f32(), ev.position.y.as_f32()),
                                        cx,
                                    );
                                }),
                            ),
                    );
                }
            }
        }

        // Camera gizmo: orbit handle in the corner of the viewport.
        layer = layer.child(
            div()
                .id("gizmo-camera")
                .absolute()
                .left(px((w - 74.0).max(8.0)))
                .top(px((h - 74.0).max(8.0)))
                .size(px(56.0))
                .rounded_full()
                .border_2()
                .border_color(c(theme::ACCENT))
                .bg(gpui::rgba(0x1d2a3acc))
                .cursor_move()
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .text_size(px(9.5))
                        .font_weight(FontWeight::BOLD)
                        .text_color(c(theme::ACCENT))
                        .child("CAM"),
                )
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, ev: &gpui::MouseDownEvent, _window, cx| {
                        this.on_gizmo_down(
                            DragTarget::Camera,
                            (ev.position.x.as_f32(), ev.position.y.as_f32()),
                            cx,
                        );
                    }),
                ),
        );

        layer.into_any_element()
    }

    fn render_viewport(&self, cx: &mut Context<Self>) -> Div {
        let quality_detail = self.quality.detail().to_string();
        let play_text = match self.play {
            PlayState::Stopped => "STOPPED",
            PlayState::Playing => "PLAYING",
            PlayState::Paused => "PAUSED",
        };
        let play_color = match self.play {
            PlayState::Stopped => theme::TEXT_DIM,
            PlayState::Playing => theme::GREEN,
            PlayState::Paused => theme::YELLOW,
        };

        div()
            .relative()
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_hidden()
            .bg(c(theme::VIEWPORT_BG))
            .child(
                canvas(
                    {
                        let vb = self.viewport_bounds.clone();
                        move |bounds, _window, _cx| {
                            vb.set(bounds);
                        }
                    },
                    move |bounds, _state, window, _cx| {
                        // Subtle grid so the empty viewport reads as a 3D canvas.
                        let step = 28.0_f32;
                        let mut x = 0.0_f32;
                        let mut ix = 0;
                        while x < bounds.size.width.as_f32() {
                            let color = if ix % 4 == 0 {
                                theme::VIEWPORT_GRID_MAJOR
                            } else {
                                theme::VIEWPORT_GRID
                            };
                            let line = Bounds {
                                origin: point(bounds.origin.x + px(x), bounds.origin.y),
                                size: size(px(1.0), bounds.size.height),
                            };
                            window.paint_quad(fill(line, c(color)));
                            x += step;
                            ix += 1;
                        }
                        let mut y = 0.0_f32;
                        let mut iy = 0;
                        while y < bounds.size.height.as_f32() {
                            let color = if iy % 4 == 0 {
                                theme::VIEWPORT_GRID_MAJOR
                            } else {
                                theme::VIEWPORT_GRID
                            };
                            let line = Bounds {
                                origin: point(bounds.origin.x, bounds.origin.y + px(y)),
                                size: size(bounds.size.width, px(1.0)),
                            };
                            window.paint_quad(fill(line, c(color)));
                            y += step;
                            iy += 1;
                        }
                    },
                )
                .size_full(),
            )
            // Top-left: viewport badge.
            .child(
                div()
                    .absolute()
                    .top_2()
                    .left_2()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(c(theme::BG_PANEL))
                    .border_1()
                    .border_color(c(theme::BORDER))
                    .child(div().size(px(6.0)).rounded_full().bg(c(play_color)))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(c(theme::TEXT_DIM))
                            .child("VIEWPORT"),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(theme::TEXT_FAINT))
                            .child(SharedString::from(format!("{} · {}", self.quality.label(), play_text))),
                    ),
            )
            // Top-right: quality detail.
            .child(
                div()
                    .absolute()
                    .top_2()
                    .right_2()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(c(theme::BG_PANEL))
                    .border_1()
                    .border_color(c(theme::BORDER))
                    .text_size(px(10.5))
                    .text_color(c(theme::TEXT_FAINT))
                    .child(SharedString::from(quality_detail)),
            )
            // Centre: live engine frame, or placeholder card.
            .child(if let Some(frame) = self.frame.clone() {
                div()
                    .absolute()
                    .inset_0()
                    .child(
                        img(ImageSource::Render(frame))
                            .size_full()
                            .object_fit(ObjectFit::Fill),
                    )
                    .into_any_element()
            } else {
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .items_center()
                            .gap_3()
                            .px_6()
                            .py_5()
                            .rounded_md()
                            .bg(c(theme::BG_PANEL))
                            .opacity(0.92)
                            .border_1()
                            .border_color(c(theme::BORDER_STRONG))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(c(theme::TEXT))
                                    .child("Engine Viewport"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(c(theme::TEXT_DIM))
                                    .child("Vulkan ray-traced output will render here once the engine bridge is attached."),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_2()
                                    .mt(px(2.0))
                                    .child(Self::chip("W / S  throttle"))
                                    .child(Self::chip("A / D  steer"))
                                    .child(Self::chip("RMB  orbit"))
                                    .child(Self::chip("Wheel  zoom")),
                            ),
                    )
                    .into_any_element()
            })
            // Bottom-left: camera / scene summary.
            .child(
                div()
                    .absolute()
                    .bottom_2()
                    .left_2()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(c(theme::BG_PANEL))
                    .border_1()
                    .border_color(c(theme::BORDER))
                    .text_size(px(10.5))
                    .text_color(c(theme::TEXT_FAINT))
                    .child("camera  orbit · pivot follows car X/Z")
                    .child(div().w(px(1.0)).h(px(12.0)).bg(c(theme::BORDER)))
                    .child("60.0° fov"),
            )
            .child(self.render_gizmos(cx))
    }

    fn ui_button(
        id: impl Into<SharedString>,
        label: &str,
        active: bool,
        accent: u32,
        listener: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
    ) -> gpui::Stateful<Div> {
        div()
            .id(id.into())
            .flex()
            .items_center()
            .justify_center()
            .px_2()
            .py_1()
            .rounded_sm()
            .cursor_pointer()
            .text_size(px(11.0))
            .text_color(c(if active { theme::BG_APP } else { theme::TEXT_DIM }))
            .bg(c(if active { accent } else { theme::BG_INPUT }))
            .border_1()
            .border_color(c(if active { accent } else { theme::BORDER }))
            .hover(|s| s.bg(c(theme::BG_HOVER)))
            .child(SharedString::from(label.to_string()))
            .on_click(listener)
    }

    fn section_label(text: &str) -> Div {
        div()
            .px_3()
            .pt_3()
            .pb_1()
            .text_size(px(9.5))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(c(theme::TEXT_FAINT))
            .child(SharedString::from(text.to_string()))
    }

    fn render_right_panel(&self, cx: &mut Context<Self>) -> Div {
        let mut tabs = div()
            .flex()
            .flex_row()
            .items_center()
            .h(px(28.0))
            .bg(c(theme::BG_PANEL_HEADER))
            .border_b_1()
            .border_color(c(theme::BORDER));
        for (tab, label) in [
            (RightTab::Inspector, "Inspector"),
            (RightTab::Materials, "Materials"),
            (RightTab::RenderLab, "Render Lab"),
        ] {
            let active = self.right_tab == tab;
            tabs = tabs.child(
                div()
                    .id(SharedString::from(format!("rtab-{label}")))
                    .flex()
                    .flex_row()
                    .items_center()
                    .h_full()
                    .px_3()
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .font_weight(if active {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(c(if active { theme::TEXT } else { theme::TEXT_DIM }))
                    .bg(c(if active { theme::BG_TAB_ACTIVE } else { theme::BG_PANEL_HEADER }))
                    .border_b_1()
                    .border_color(c(if active { theme::ACCENT } else { theme::BG_PANEL_HEADER }))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child(label)
                    .on_click(cx.listener(move |this, _ev, _w, cx| {
                        if this.right_tab != tab {
                            this.right_tab = tab;
                            cx.notify();
                        }
                    })),
            );
        }
        let body: gpui::AnyElement = match self.right_tab {
            RightTab::Inspector => self.render_inspector_tab(cx).into_any_element(),
            RightTab::Materials => self.render_materials_tab(cx).into_any_element(),
            RightTab::RenderLab => self.render_render_lab(cx).into_any_element(),
        };
        div()
            .flex()
            .flex_col()
            .w(px(310.0))
            .h_full()
            .flex_none()
            .bg(c(theme::BG_PANEL))
            .border_l_1()
            .border_color(c(theme::BORDER))
            .child(tabs)
            .child(body)
    }

    fn render_inspector_tab(&self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let selected = self
            .nodes
            .iter()
            .find(|n| n.id == self.selected)
            .unwrap_or(&self.nodes[0]);
        let rows = scene::inspector_rows(selected);

        let mut body = div()
            .id("inspector-scroll")
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .bg(c(theme::BG_PANEL));

        // Selected node header.
        body = body.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .px_3()
                .py_3()
                .border_b_1()
                .border_color(c(theme::BORDER))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(div().size(px(8.0)).rounded_sm().bg(c(selected.kind.accent())))
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(c(theme::TEXT))
                                .child(SharedString::from(selected.name.clone())),
                        ),
                )
                .child(
                    div()
                        .px_2()
                        .py_1()
                        .rounded_sm()
                        .bg(c(theme::BG_INPUT))
                        .border_1()
                        .border_color(c(theme::BORDER))
                        .text_size(px(9.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(selected.kind.accent()))
                        .child(SharedString::from(selected.kind.badge())),
                ),
        );

        let mut current_section = "";
        for (section, key, value) in rows {
            if section != current_section {
                current_section = section;
                body = body.child(
                    div()
                        .px_3()
                        .pt_3()
                        .pb_1()
                        .text_size(px(9.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(theme::TEXT_FAINT))
                        .child(SharedString::from(section)),
                );
            }
            body = body.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .mx_2()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(theme::TEXT_DIM))
                            .child(SharedString::from(key)),
                    )
                    .child(
                        div()
                            .font_family("DejaVu Sans Mono")
                            .text_size(px(11.0))
                            .text_color(c(theme::TEXT))
                            .child(SharedString::from(value)),
                    ),
            );
        }

        // Mesh actions: attach/detach script, edit material, delete mesh.
        let mesh_idx = self
            .scene_objects
            .iter()
            .position(|m| m.node_id == selected.id);
        if let Some(mi) = mesh_idx {
            let node_id = selected.id;
            body = body.child(Self::section_label("SCRIPT COMPONENT"));
            body = body.child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .gap_2()
                    .px_3()
                    .pb_2()
                    .child(Self::ui_button(
                        "insp-toggle-script",
                        if self.script_attached { "Detach Script" } else { "Attach Script" },
                        self.script_attached,
                        theme::ACCENT,
                        cx.listener(|this, _ev, _w, cx| {
                            let next = !this.script_attached;
                            this.set_script_attached(next, cx);
                        }),
                    ))
                    .child(Self::ui_button(
                        "insp-edit-mat",
                        "Edit Material",
                        false,
                        theme::ACCENT,
                        cx.listener(move |this, _ev, _w, cx| {
                            this.selected_material = mi;
                            this.right_tab = RightTab::Materials;
                            cx.notify();
                        }),
                    )),
            );
            body = body.child(Self::section_label("MESH"));
            body = body.child(
                div().flex().flex_row().gap_2().px_3().pb_3().child(Self::ui_button(
                    "insp-delete",
                    "Delete Mesh",
                    false,
                    theme::RED,
                    cx.listener(move |this, _ev, _w, cx| {
                        this.delete_mesh_by_node(node_id, cx);
                    }),
                )),
            );
        }

        body.into_any_element()
    }

    fn render_materials_tab(&self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let mut body = div()
            .id("mat-scroll")
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .bg(c(theme::BG_PANEL));

        body = body.child(Self::section_label("MATERIAL VIEWER"));
        if self.scene_objects.is_empty() {
            body = body.child(
                div()
                    .px_3()
                    .py_2()
                    .text_size(px(11.0))
                    .text_color(c(theme::TEXT_FAINT))
                    .child("No meshes — add one from the toolbar."),
            );
        }
        for (i, m) in self.scene_objects.iter().enumerate() {
            let selected = i == self.selected_material;
            body = body.child(
                div()
                    .id(SharedString::from(format!("mat-{i}")))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .mx_2()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .cursor_pointer()
                    .bg(c(if selected { theme::BG_SELECTED } else { theme::BG_PANEL }))
                    .border_l_1()
                    .border_color(c(if selected { theme::ACCENT } else { theme::BG_PANEL }))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child(
                        div()
                            .size(px(16.0))
                            .rounded_sm()
                            .bg(c(m.albedo))
                            .border_1()
                            .border_color(c(theme::BORDER_STRONG)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .truncate()
                            .text_size(px(11.5))
                            .text_color(c(theme::TEXT))
                            .child(SharedString::from(m.name.clone())),
                    )
                    .child(
                        div()
                            .font_family("DejaVu Sans Mono")
                            .text_size(px(9.5))
                            .text_color(c(theme::TEXT_FAINT))
                            .child(SharedString::from(format!(
                                "M{:.0} R{:.0}",
                                m.metallic * 100.0,
                                m.roughness * 100.0
                            ))),
                    )
                    .on_click(cx.listener(move |this, _ev, _w, cx| {
                        this.selected_material = i;
                        cx.notify();
                    })),
            );
        }

        let Some(m) = self.scene_objects.get(self.selected_material) else {
            return body.into_any_element();
        };

        body = body.child(Self::section_label("MATERIAL EDITOR"));
        body = body.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap_3()
                .mx_2()
                .p_2()
                .rounded_sm()
                .bg(c(theme::BG_INPUT))
                .border_1()
                .border_color(c(theme::BORDER))
                .child(
                    div()
                        .size(px(44.0))
                        .rounded_md()
                        .bg(c(m.albedo))
                        .border_1()
                        .border_color(c(theme::BORDER_STRONG)),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(SharedString::from(m.name.clone())),
                        )
                        .child(
                            div()
                                .font_family("DejaVu Sans Mono")
                                .text_size(px(10.0))
                                .text_color(c(theme::TEXT_DIM))
                                .child(SharedString::from(format!(
                                    "#{:06X} · metal {:.2} · rough {:.2}",
                                    m.albedo, m.metallic, m.roughness
                                ))),
                        )
                        .child(
                            div()
                                .text_size(px(10.0))
                                .text_color(c(if m.emission != 0 {
                                    theme::YELLOW
                                } else {
                                    theme::TEXT_FAINT
                                }))
                                .child(if m.emission != 0 {
                                    "emissive"
                                } else {
                                    "no emission"
                                }),
                        ),
                ),
        );

        // Albedo swatches.
        body = body.child(Self::section_label("ALBEDO"));
        let mut row = div().flex().flex_row().flex_wrap().gap_1().px_3().pb_2();
        for hex in ALBEDO_SWATCHES {
            let active = m.albedo == hex;
            row = row.child(
                Self::ui_button(
                    SharedString::from(format!("sw-{hex:06x}")),
                    "",
                    false,
                    theme::ACCENT,
                    cx.listener(move |this, _ev, _w, cx| {
                        this.update_selected_material(cx, |d| d.albedo = hex);
                    }),
                )
                .w(px(20.0))
                .h(px(18.0))
                .bg(c(hex))
                .border_2()
                .border_color(c(if active { theme::TEXT } else { theme::BORDER })),
            );
        }
        body = body.child(row);

        // Metallic.
        body = body.child(Self::section_label("METALLIC"));
        let mut row = div().flex().flex_row().items_center().gap_1().px_3().pb_2().child(
            div()
                .w(px(70.0))
                .text_size(px(11.0))
                .text_color(c(theme::TEXT_DIM))
                .child(SharedString::from(format!("{:.2}", m.metallic))),
        );
        for v in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            row = row.child(Self::ui_button(
                SharedString::from(format!("mt-{v:.2}")),
                &format!("{v:.2}"),
                (m.metallic - v).abs() < 0.01,
                theme::ACCENT,
                cx.listener(move |this, _ev, _w, cx| {
                    this.update_selected_material(cx, |d| d.metallic = v);
                }),
            ));
        }
        body = body.child(row);

        // Roughness.
        body = body.child(Self::section_label("ROUGHNESS"));
        let mut row = div().flex().flex_row().items_center().gap_1().px_3().pb_2().child(
            div()
                .w(px(70.0))
                .text_size(px(11.0))
                .text_color(c(theme::TEXT_DIM))
                .child(SharedString::from(format!("{:.2}", m.roughness))),
        );
        for v in [0.05f32, 0.2, 0.4, 0.65, 0.9] {
            row = row.child(Self::ui_button(
                SharedString::from(format!("rg-{v:.2}")),
                &format!("{v:.2}"),
                (m.roughness - v).abs() < 0.01,
                theme::ACCENT,
                cx.listener(move |this, _ev, _w, cx| {
                    this.update_selected_material(cx, |d| d.roughness = v);
                }),
            ));
        }
        body = body.child(row);

        // Emission.
        body = body.child(Self::section_label("EMISSION"));
        let mut row = div().flex().flex_row().items_center().gap_1().px_3().pb_3();
        for (label, hex) in [
            ("Off", 0u32),
            ("Warm", 0xffb060),
            ("Cool", 0x60a0ff),
            ("Green", 0x66ff88),
            ("Red", 0xff5577),
        ] {
            let active = m.emission == hex;
            row = row.child(
                Self::ui_button(
                    SharedString::from(format!("em-{label}")),
                    label,
                    active,
                    theme::YELLOW,
                    cx.listener(move |this, _ev, _w, cx| {
                        this.update_selected_material(cx, |d| d.emission = hex);
                    }),
                ),
            );
        }
        body = body.child(row);

        body.into_any_element()
    }

    fn render_render_lab(&self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let mut body = div()
            .id("rl-scroll")
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .bg(c(theme::BG_PANEL));

        // Quality preset.
        body = body.child(Self::section_label("QUALITY PRESET"));
        let mut row = div().flex().flex_row().gap_1().px_3().pb_2();
        for q in [Quality::Low, Quality::Medium, Quality::High] {
            let active = self.quality == q;
            row = row.child(Self::ui_button(
                SharedString::from(format!("rl-q-{}", q.label())),
                q.label(),
                active,
                theme::ACCENT,
                cx.listener(move |this, _ev, _w, cx| this.set_quality(q, cx)),
            ));
        }
        body = body.child(row);
        body = body.child(
            div()
                .px_3()
                .pb_2()
                .text_size(px(10.5))
                .text_color(c(theme::TEXT_FAINT))
                .child(SharedString::from(self.quality.detail())),
        );

        // Ray tracer: max bounces + RT fallbacks.
        body = body.child(Self::section_label("RAY TRACER"));
        let mut row = div()
            .flex()
            .flex_row()
            .items_center()
            .gap_1()
            .px_3()
            .pb_2()
            .child(
                div()
                    .w(px(84.0))
                    .text_size(px(11.0))
                    .text_color(c(theme::TEXT_DIM))
                    .child("Max bounces"),
            );
        for (label, v) in [("Auto", 0i32), ("1", 1), ("2", 2), ("4", 4), ("8", 8)] {
            let active = self.rl_bounces == v;
            row = row.child(Self::ui_button(
                SharedString::from(format!("rl-b-{label}")),
                label,
                active,
                theme::ACCENT,
                cx.listener(move |this, _ev, _w, cx| {
                    this.set_render_lab("bounces", v as f32, cx);
                }),
            ));
        }
        body = body.child(row);
        let mut row = div()
            .flex()
            .flex_row()
            .items_center()
            .gap_1()
            .px_3()
            .pb_2()
            .child(
                div()
                    .w(px(84.0))
                    .text_size(px(11.0))
                    .text_color(c(theme::TEXT_DIM))
                    .child("RT fallbacks"),
            );
        for (label, on) in [("On", true), ("Off", false)] {
            let active = self.rl_rt_fallbacks == on;
            row = row.child(Self::ui_button(
                SharedString::from(format!("rl-rt-{label}")),
                label,
                active,
                theme::ACCENT,
                cx.listener(move |this, _ev, _w, cx| {
                    this.set_render_lab("rt", if on { 1.0 } else { 0.0 }, cx);
                }),
            ));
        }
        body = body.child(row);

        // Tonemap exposure.
        body = body.child(Self::section_label("TONEMAP"));
        let mut row = div()
            .flex()
            .flex_row()
            .items_center()
            .gap_1()
            .px_3()
            .pb_2()
            .child(
                div()
                    .w(px(84.0))
                    .text_size(px(11.0))
                    .text_color(c(theme::TEXT_DIM))
                    .child("Exposure"),
            );
        for v in [0.6f32, 1.0, 1.5, 2.2] {
            let active = (self.rl_exposure - v).abs() < 0.03;
            row = row.child(Self::ui_button(
                SharedString::from(format!("rl-exp-{v:.1}")),
                &format!("{v:.1}"),
                active,
                theme::ACCENT,
                cx.listener(move |this, _ev, _w, cx| {
                    this.set_render_lab("exposure", v, cx);
                }),
            ));
        }
        body = body.child(row);

        // Light intensity.
        body = body.child(Self::section_label("LIGHT"));
        let mut row = div()
            .flex()
            .flex_row()
            .items_center()
            .gap_1()
            .px_3()
            .pb_2()
            .child(
                div()
                    .w(px(84.0))
                    .text_size(px(11.0))
                    .text_color(c(theme::TEXT_DIM))
                    .child("Intensity"),
            );
        for v in [0.5f32, 1.0, 1.5, 2.5] {
            let active = (self.rl_light - v).abs() < 0.03;
            row = row.child(Self::ui_button(
                SharedString::from(format!("rl-li-{v:.1}")),
                &format!("{v:.1}"),
                active,
                theme::ACCENT,
                cx.listener(move |this, _ev, _w, cx| {
                    this.set_render_lab("light", v, cx);
                }),
            ));
        }
        body = body.child(row);

        // Actions.
        body = body.child(Self::section_label("ACTIONS"));
        body = body.child(
            div()
                .flex()
                .flex_row()
                .gap_2()
                .px_3()
                .pb_3()
                .child(Self::ui_button(
                    "rl-reset-accum",
                    "Reset Accumulation",
                    false,
                    theme::ACCENT,
                    cx.listener(|this, _ev, _w, cx| {
                        if let Some(engine) = this.engine.as_mut() {
                            engine.reset_accumulation();
                        }
                        this.log(LogLevel::Cmd, "accumulation reset");
                        cx.notify();
                    }),
                ))
                .child(Self::ui_button(
                    "rl-reset-all",
                    "Reset Settings",
                    false,
                    theme::ACCENT,
                    cx.listener(|this, _ev, _w, cx| this.reset_render_lab(cx)),
                )),
        );

        // Status readout.
        body = body.child(Self::section_label("STATUS"));
        let effective_bounces = if self.rl_bounces > 0 {
            self.rl_bounces
        } else {
            self.quality.default_bounces()
        };
        let (res_text, frames_text) = match self.engine.as_ref() {
            Some(e) => (format!("{}×{}", e.width, e.height), format!("{}", self.engine_frames)),
            None => ("—".into(), "0".into()),
        };
        for (k, v) in [
            ("Resolution", res_text),
            ("Frames", frames_text),
            ("Bounces", format!("{effective_bounces}{}", if self.rl_bounces > 0 { " (override)" } else { " (auto)" })),
            ("RT fallbacks", if self.rl_rt_fallbacks { "on".into() } else { "off".into() }),
            ("Exposure", format!("{:.2}", self.rl_exposure)),
            ("Light scale", format!("{:.2}", self.rl_light)),
        ] {
            body = body.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .mx_2()
                    .px_2()
                    .py_1()
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(theme::TEXT_DIM))
                            .child(SharedString::from(k)),
                    )
                    .child(
                        div()
                            .font_family("DejaVu Sans Mono")
                            .text_size(px(11.0))
                            .text_color(c(theme::TEXT))
                            .child(SharedString::from(v)),
                    ),
            );
        }
        body = body.child(div().h(px(12.0)));
        body.into_any_element()
    }

    fn render_bottom(&self, cx: &mut Context<Self>) -> Div {
        let mut tabs = div().flex().flex_row().items_center();
        for (tab, label) in [
            (BottomTab::Script, "Script"),
            (BottomTab::Console, "Console"),
            (BottomTab::Assets, "Assets"),
        ] {
            let active = self.bottom_tab == tab;
            let id = SharedString::from(format!("bottom-tab-{label}"));
            tabs = tabs.child(
                div()
                    .id(id)
                    .flex()
                    .flex_row()
                    .items_center()
                    .h_full()
                    .px_3()
                    .cursor_pointer()
                    .text_size(px(11.0))
                    .font_weight(if active {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(c(if active { theme::TEXT } else { theme::TEXT_DIM }))
                    .bg(c(if active { theme::BG_TAB_ACTIVE } else { theme::BG_PANEL_HEADER }))
                    .border_b_1()
                    .border_color(c(if active { theme::ACCENT } else { theme::BG_PANEL_HEADER }))
                    .hover(|s| s.bg(c(theme::BG_HOVER)))
                    .child(label)
                    .on_click(cx.listener(move |this, _ev, _window, cx| {
                        if this.bottom_tab != tab {
                            this.bottom_tab = tab;
                            cx.notify();
                        }
                    })),
            );
        }

        let header = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(28.0))
            .bg(c(theme::BG_PANEL_HEADER))
            .border_b_1()
            .border_color(c(theme::BORDER))
            .child(tabs)
            .child(
                div()
                    .pr_3()
                    .text_size(px(10.5))
                    .text_color(c(theme::TEXT_FAINT))
                    .child(match self.bottom_tab {
                        BottomTab::Script => format!("lua · {}", self.script_status),
                        BottomTab::Console => format!("{} lines", self.logs.len()),
                        BottomTab::Assets => format!("{} assets", scene::assets().len()),
                    }),
            );

        let content: gpui::AnyElement = match self.bottom_tab {
            BottomTab::Script => self.render_script_editor(cx).into_any_element(),
            BottomTab::Console => {
                let mut lines = div()
                    .id("console-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px_3()
                    .py_2()
                    .bg(c(theme::BG_INPUT))
                    .font_family("DejaVu Sans Mono");
                for line in &self.logs {
                    let color = match line.level {
                        LogLevel::Info => theme::TEXT_DIM,
                        LogLevel::Ok => theme::GREEN,
                        LogLevel::Warn => theme::YELLOW,
                        LogLevel::Cmd => theme::ACCENT,
                    };
                    lines = lines.child(
                        div()
                            .flex()
                            .flex_row()
                            .gap_2()
                            .py(px(1.0))
                            .child(div().text_size(px(11.0)).text_color(c(color)).child("›"))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(c(theme::TEXT))
                                    .child(SharedString::from(line.text.clone())),
                            ),
                    );
                }
                lines.into_any_element()
            }
            BottomTab::Assets => {
                let mut rows = div()
                    .id("assets-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px_3()
                    .py_2()
                    .bg(c(theme::BG_INPUT));
                for asset in scene::assets() {
                    rows = rows.child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .py(px(2.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_2()
                                    .child(div().size(px(6.0)).rounded_sm().bg(c(asset.color)))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(c(theme::TEXT))
                                            .child(asset.name),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(c(theme::TEXT_FAINT))
                                            .child(asset.kind),
                                    ),
                            )
                            .child(
                                div()
                                    .font_family("DejaVu Sans Mono")
                                    .text_size(px(10.5))
                                    .text_color(c(theme::TEXT_DIM))
                                    .child(asset.size),
                            ),
                    );
                }
                rows.into_any_element()
            }
        };

        div()
            .flex()
            .flex_col()
            .h(px(150.0))
            .flex_none()
            .bg(c(theme::BG_PANEL))
            .border_t_1()
            .border_color(c(theme::BORDER))
            .child(header)
            .child(content)
    }

    fn render_status(&self) -> Div {
        let (state_label, state_color) = match self.play {
            PlayState::Stopped => ("Ready", theme::GREEN),
            PlayState::Playing => ("Playing", theme::GREEN),
            PlayState::Paused => ("Paused", theme::YELLOW),
        };
        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(24.0))
            .px_3()
            .bg(c(theme::BG_TOOLBAR))
            .border_t_1()
            .border_color(c(theme::BORDER))
            .text_size(px(11.0))
            .text_color(c(theme::TEXT_DIM))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .child(div().size(px(6.0)).rounded_full().bg(c(state_color)))
                            .child(SharedString::from(state_label)),
                    )
                    .child(SharedString::from(format!("tool: {}", self.tool.label())))
                    .child(SharedString::from(format!("quality: {}", self.quality.label()))),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_3()
                    .child(SharedString::from(format!(
                        "project: script · {} meshes",
                        self.nodes.iter().filter(|n| n.kind == NodeKind::Mesh).count()
                    )))
                    .child("Vulkan · Lua 5.4"),
            )
    }
}

impl Render for Editor {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("editor-root")
            .track_focus(&self.focus)
            .on_action(cx.listener(Self::toggle_play))
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(c(theme::BG_APP))
            .font_family("DejaVu Sans")
            .text_color(c(theme::TEXT))
            .text_size(px(12.5))
            .child(self.render_menubar())
            .child(self.render_toolbar(cx))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_1()
                    .min_h_0()
                    .child(self.render_outliner(cx))
                    .child(self.render_viewport(cx))
                    .child(self.render_right_panel(cx)),
            )
            .child(self.render_bottom(cx))
            .child(self.render_status())
    }
}

fn vsub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn vdot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn vcross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn vnorm(a: [f32; 3]) -> [f32; 3] {
    let l = vdot(a, a).sqrt().max(1e-6);
    [a[0] / l, a[1] / l, a[2] / l]
}
