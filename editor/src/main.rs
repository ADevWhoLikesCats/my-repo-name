mod editor;
mod engine;
mod scene;
mod theme;

use editor::Editor;
use gpui::prelude::*;
use gpui::{App, Bounds, KeyBinding, TitlebarOptions, WindowBounds, WindowOptions, px, size};

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    gpui_platform::application().run(|cx: &mut App| {
        cx.bind_keys([KeyBinding::new("ctrl-alt-p", editor::TogglePlay, None)]);
        let bounds = Bounds::centered(None, size(px(1440.0), px(900.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("vkengine editor".into()),
                    ..Default::default()
                }),
                app_id: Some("vkengine-editor".into()),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| Editor::new(window, cx)),
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}
