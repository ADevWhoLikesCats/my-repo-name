// Platform abstraction for windowing, input, timing and Vulkan surface creation.
//
// Engine/renderer code only talks to this interface (never to GLFW/X11/Wayland
// directly). A backend (currently GLFW, see glfw_platform.cpp) implements
// platform::Window and the free functions below. Other backends -- e.g. a
// window/surface owned by an external editor UI -- can implement the same
// interface and be selected at build or run time.
#pragma once

#include <vulkan/vulkan.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace platform {

// Logical keys the engine cares about. Backends map their native codes here.
enum class Key {
    W, A, S, D,
    Up, Down, Left, Right,
    Space, LeftShift, LeftControl,
    Escape, Enter, Backspace, Tab,
    Q, E, R, F, G, H, M, P, V, Z, X, C, B, N, T, Y, U, I, O, J, K, L,
};

enum class MouseButton { Left, Right, Middle };

struct FramebufferSize {
    int width = 0;
    int height = 0;
};

struct CursorPosition {
    double x = 0.0;
    double y = 0.0;
};

// Native window handles for embedding / external integration.
// `kind` tells the consumer which fields are valid.
struct NativeWindowHandle {
    enum class Kind { None, X11, Wayland, Win32 };
    Kind kind = Kind::None;
    void* display = nullptr; // X11 Display*, wl_display*, HMODULE (Win32)
    void* surface = nullptr; // X11 Window, wl_surface*, HWND
};

// Event callbacks. Called from pollEvents()/waitEvents() on the main thread.
struct WindowCallbacks {
    std::function<void(int width, int height)> onFramebufferResize;
    std::function<void(double yOffset)> onScroll;
};

struct WindowDesc {
    int width = 1280;
    int height = 720;
    std::string title;
    bool resizable = true;
};

// A platform window with a Vulkan-presentable surface.
class Window {
public:
    virtual ~Window() = default;

    virtual bool shouldClose() const = 0;
    virtual void setShouldClose(bool value) = 0;
    virtual void hide() = 0;

    // Size of the drawable framebuffer in pixels (may differ from window size
    // on HiDPI displays).
    virtual FramebufferSize framebufferSize() const = 0;
    virtual CursorPosition cursorPosition() const = 0;

    // Polled input state.
    virtual bool keyDown(Key key) const = 0;
    virtual bool mouseButtonDown(MouseButton button) const = 0;

    virtual void setCallbacks(WindowCallbacks callbacks) = 0;

    // Opaque handle to the underlying native window (for embedding).
    virtual NativeWindowHandle nativeHandle() const = 0;

    // Vulkan integration: extensions required at instance creation and the
    // surface created from this window's native handle.
    virtual std::vector<const char*> requiredInstanceExtensions() const = 0;
    virtual VkResult createVulkanSurface(VkInstance instance,
                                         VkSurfaceKHR* surface) const = 0;
};

// ---- Process-wide platform functions ---------------------------------------
bool init();
void shutdown();
void pollEvents();
void waitEvents();
double timeSeconds();

// Creates a window with an associated Vulkan surface-capable native handle.
// Returns nullptr on failure.
std::unique_ptr<Window> createWindow(const WindowDesc& desc);

} // namespace platform
