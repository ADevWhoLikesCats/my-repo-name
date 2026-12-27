// GLFW backend for the platform abstraction.
#include "platform/platform.hpp"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#if defined(__linux__)
#define GLFW_EXPOSE_NATIVE_X11
#define GLFW_EXPOSE_NATIVE_WAYLAND
#elif defined(_WIN32)
#define GLFW_EXPOSE_NATIVE_WIN32
#endif
#include <GLFW/glfw3native.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace platform {
namespace {

int toGlfwKey(Key key) {
    switch (key) {
        case Key::W: return GLFW_KEY_W;
        case Key::A: return GLFW_KEY_A;
        case Key::S: return GLFW_KEY_S;
        case Key::D: return GLFW_KEY_D;
        case Key::Up: return GLFW_KEY_UP;
        case Key::Down: return GLFW_KEY_DOWN;
        case Key::Left: return GLFW_KEY_LEFT;
        case Key::Right: return GLFW_KEY_RIGHT;
        case Key::Space: return GLFW_KEY_SPACE;
        case Key::LeftShift: return GLFW_KEY_LEFT_SHIFT;
        case Key::LeftControl: return GLFW_KEY_LEFT_CONTROL;
        case Key::Escape: return GLFW_KEY_ESCAPE;
        case Key::Enter: return GLFW_KEY_ENTER;
        case Key::Backspace: return GLFW_KEY_BACKSPACE;
        case Key::Tab: return GLFW_KEY_TAB;
        case Key::Q: return GLFW_KEY_Q;
        case Key::E: return GLFW_KEY_E;
        case Key::R: return GLFW_KEY_R;
        case Key::F: return GLFW_KEY_F;
        case Key::G: return GLFW_KEY_G;
        case Key::H: return GLFW_KEY_H;
        case Key::M: return GLFW_KEY_M;
        case Key::P: return GLFW_KEY_P;
        case Key::V: return GLFW_KEY_V;
        case Key::Z: return GLFW_KEY_Z;
        case Key::X: return GLFW_KEY_X;
        case Key::C: return GLFW_KEY_C;
        case Key::B: return GLFW_KEY_B;
        case Key::N: return GLFW_KEY_N;
        case Key::T: return GLFW_KEY_T;
        case Key::Y: return GLFW_KEY_Y;
        case Key::U: return GLFW_KEY_U;
        case Key::I: return GLFW_KEY_I;
        case Key::O: return GLFW_KEY_O;
        case Key::J: return GLFW_KEY_J;
        case Key::K: return GLFW_KEY_K;
        case Key::L: return GLFW_KEY_L;
    }
    return GLFW_KEY_UNKNOWN;
}

int toGlfwButton(MouseButton button) {
    switch (button) {
        case MouseButton::Left: return GLFW_MOUSE_BUTTON_LEFT;
        case MouseButton::Right: return GLFW_MOUSE_BUTTON_RIGHT;
        case MouseButton::Middle: return GLFW_MOUSE_BUTTON_MIDDLE;
    }
    return GLFW_MOUSE_BUTTON_LEFT;
}

class GlfwWindow final : public Window {
public:
    GlfwWindow(GLFWwindow* handle, WindowCallbacks callbacks)
        : handle_(handle), callbacks_(std::move(callbacks)) {
        glfwSetWindowUserPointer(handle_, this);
        glfwSetFramebufferSizeCallback(handle_, &GlfwWindow::onFramebufferResize);
        glfwSetScrollCallback(handle_, &GlfwWindow::onScroll);
    }

    ~GlfwWindow() override {
        if (handle_) {
            glfwSetWindowUserPointer(handle_, nullptr);
            glfwDestroyWindow(handle_);
            handle_ = nullptr;
        }
    }

    GlfwWindow(const GlfwWindow&) = delete;
    GlfwWindow& operator=(const GlfwWindow&) = delete;

    bool shouldClose() const override { return glfwWindowShouldClose(handle_) != 0; }
    void setShouldClose(bool value) override {
        glfwSetWindowShouldClose(handle_, value ? GLFW_TRUE : GLFW_FALSE);
    }

    void hide() override { glfwHideWindow(handle_); }

    FramebufferSize framebufferSize() const override {
        FramebufferSize size;
        glfwGetFramebufferSize(handle_, &size.width, &size.height);
        return size;
    }

    CursorPosition cursorPosition() const override {
        CursorPosition pos;
        glfwGetCursorPos(handle_, &pos.x, &pos.y);
        return pos;
    }

    bool keyDown(Key key) const override {
        return glfwGetKey(handle_, toGlfwKey(key)) == GLFW_PRESS;
    }

    bool mouseButtonDown(MouseButton button) const override {
        return glfwGetMouseButton(handle_, toGlfwButton(button)) == GLFW_PRESS;
    }

    void setCallbacks(WindowCallbacks callbacks) override {
        callbacks_ = std::move(callbacks);
    }

    NativeWindowHandle nativeHandle() const override {
        NativeWindowHandle handle;
#if defined(__linux__)
        if (GLFWwindow* w = handle_) {
            if (Display* display = glfwGetX11Display()) {
                auto xid = glfwGetX11Window(w);
                if (xid != 0) {
                    handle.kind = NativeWindowHandle::Kind::X11;
                    handle.display = display;
                    handle.surface = reinterpret_cast<void*>(static_cast<uintptr_t>(xid));
                    return handle;
                }
            }
            if (wl_display* display = glfwGetWaylandDisplay()) {
                if (wl_surface* surface = glfwGetWaylandWindow(w)) {
                    handle.kind = NativeWindowHandle::Kind::Wayland;
                    handle.display = display;
                    handle.surface = surface;
                    return handle;
                }
            }
        }
#elif defined(_WIN32)
        if (GLFWwindow* w = handle_) {
            if (HWND hwnd = glfwGetWin32Window(w)) {
                handle.kind = NativeWindowHandle::Kind::Win32;
                handle.display = GetModuleHandleW(nullptr);
                handle.surface = hwnd;
                return handle;
            }
        }
#endif
        return handle;
    }

    std::vector<const char*> requiredInstanceExtensions() const override {
        uint32_t count = 0;
        const char** names = glfwGetRequiredInstanceExtensions(&count);
        if (!names || count == 0) return {};
        return std::vector<const char*>(names, names + count);
    }

    VkResult createVulkanSurface(VkInstance instance, VkSurfaceKHR* surface) const override {
        return glfwCreateWindowSurface(instance, handle_, nullptr, surface);
    }

private:
    static void onFramebufferResize(GLFWwindow* window, int width, int height) {
        auto* self = static_cast<GlfwWindow*>(glfwGetWindowUserPointer(window));
        if (self && self->callbacks_.onFramebufferResize) {
            self->callbacks_.onFramebufferResize(width, height);
        }
    }

    static void onScroll(GLFWwindow* window, double, double yOffset) {
        auto* self = static_cast<GlfwWindow*>(glfwGetWindowUserPointer(window));
        if (self && self->callbacks_.onScroll) self->callbacks_.onScroll(yOffset);
    }

    GLFWwindow* handle_ = nullptr;
    WindowCallbacks callbacks_;
};

bool g_initialized = false;

} // namespace

bool init() {
    if (g_initialized) return true;
    if (glfwInit() != GLFW_TRUE) return false;
    g_initialized = true;
    return true;
}

void shutdown() {
    if (!g_initialized) return;
    glfwTerminate();
    g_initialized = false;
}

void pollEvents() { glfwPollEvents(); }

void waitEvents() { glfwWaitEvents(); }

double timeSeconds() { return glfwGetTime(); }

std::unique_ptr<Window> createWindow(const WindowDesc& desc) {
    if (!g_initialized && !init()) return nullptr;

    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, desc.resizable ? GLFW_TRUE : GLFW_FALSE);

    GLFWwindow* handle = glfwCreateWindow(desc.width, desc.height, desc.title.c_str(),
                                          nullptr, nullptr);
    if (!handle) return nullptr;
    return std::make_unique<GlfwWindow>(handle, WindowCallbacks{});
}

} // namespace platform
