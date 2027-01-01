// WebView2 lives on the launcher's STA. Keep Edge app mode as the fallback
// on machines without an Evergreen runtime or where initialization fails.
#include <objbase.h>
#include <oaidl.h>
#undef __uuidof
#undef MIDL_INTERFACE
#define MIDL_INTERFACE(iid) struct __declspec(uuid(iid))
#include "WebView2.h"

namespace native {
constexpr UINT REQUEST = WM_APP + 22, FAILED_INIT = WM_APP + 23;
constexpr UINT_PTR WATCHDOG = 2;
static HWND host;
static ICoreWebView2Controller *controller;
static ICoreWebView2 *view;
static bool enabled, initialized, shown;
static unsigned pendingPort;
static EventRegistrationToken navigation;

template<class I> struct Callback : I {
    // The handlers below have static storage for the entire STA lifetime.
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void **out) override {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (id != IID_IUnknown && id != __uuidof(I)) return E_NOINTERFACE;
        *out = static_cast<I *>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return 2; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
};

static void failLater() {
    if (enabled) PostMessageW(splash, FAILED_INIT, 0, 0);
}
static void close() {
    enabled = false;
    KillTimer(splash, WATCHDOG);
    if (view) {
        view->remove_NavigationCompleted(navigation);
        view->Release();
        view = nullptr;
    }
    if (controller) {
        controller->Close();
        controller->Release();
        controller = nullptr;
    }
    if (host) DestroyWindow(host);
    host = nullptr;
    shown = false;
}
static void fallback() {
    if (!enabled) return;
    close();
    if (pendingPort) {
        pendingPort = 0;
        SetEvent(reopen);
    }
}
static void resize() {
    if (!controller) return;
    RECT bounds;
    GetClientRect(host, &bounds);
    controller->put_Bounds(bounds);
}
static LRESULT CALLBACK windowProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_SIZE:
            if (controller) {
                controller->put_IsVisible(wp != SIZE_MINIMIZED);
                if (wp != SIZE_MINIMIZED) resize();
            }
            return 0;
        case WM_MOVE:
            if (controller) controller->NotifyParentWindowPositionChanged();
            return 0;
        case WM_SETFOCUS:
            if (controller) controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
            return 0;
        case WM_CLOSE:
            // Use the same orderly model/microphone shutdown as the tray's Exit command.
            SetEvent(quit);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}
static void present() {
    ShowWindow(host, IsIconic(host) ? SW_RESTORE : SW_SHOW);
    SetWindowPos(host, HWND_TOP, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_SHOWWINDOW);
    SetForegroundWindow(host);
    hideSplash();
}
static struct Loaded : Callback<ICoreWebView2NavigationCompletedEventHandler> {
    HRESULT STDMETHODCALLTYPE Invoke(ICoreWebView2 *sender, ICoreWebView2NavigationCompletedEventArgs *args) override {
        if (!enabled || sender != view || shown) return S_OK;
        BOOL ok = FALSE;
        if (FAILED(args->get_IsSuccess(&ok)) || !ok) { failLater(); return S_OK; }
        KillTimer(splash, WATCHDOG);
        shown = true;
        pendingPort = 0;
        present();
        return S_OK;
    }
} loaded;
static void navigate() {
    if (!view || !pendingPort) return;
    wchar_t url[96];
    swprintf(url, 96, L"http://127.0.0.1:%u/", pendingPort);
    if (FAILED(view->Navigate(url))) failLater();
}
static bool request(WPARAM port) {
    if (!enabled || port == 0 || port > 65535) return false;
    if (shown) { present(); return true; }
    if (!pendingPort) {
        pendingPort = (unsigned)port;
        InterlockedExchange(&stage, 3);
        SetTimer(splash, WATCHDOG, 15000, nullptr);
        navigate();
    }
    return true;
}

static struct Created : Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler> {
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT hr, ICoreWebView2Controller *result) override {
        if (!enabled) return S_OK;
        if (FAILED(hr) || !result) { failLater(); return S_OK; }
        controller = result;
        controller->AddRef();
        if (FAILED(controller->get_CoreWebView2(&view)) ||
            FAILED(view->add_NavigationCompleted(&loaded, &navigation))) {
            failLater();
            return S_OK;
        }
        ICoreWebView2Settings *settings = nullptr;
        if (SUCCEEDED(view->get_Settings(&settings))) {
            settings->put_IsStatusBarEnabled(FALSE);
            settings->put_AreDefaultContextMenusEnabled(FALSE);
            ICoreWebView2Settings4 *extra = nullptr;
            if (SUCCEEDED(settings->QueryInterface(__uuidof(ICoreWebView2Settings4), (void **)&extra))) {
                extra->put_IsGeneralAutofillEnabled(FALSE);
                extra->put_IsPasswordAutosaveEnabled(FALSE);
                extra->Release();
            }
            settings->Release();
        }
        resize();
        navigate();
        return S_OK;
    }
} created;

static struct Environment : Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler> {
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT hr, ICoreWebView2Environment *env) override {
        if (!enabled) return S_OK;
        ICoreWebView2Environment10 *api = nullptr;
        ICoreWebView2ControllerOptions *options = nullptr;
        if (FAILED(hr) || !env ||
            FAILED(env->QueryInterface(__uuidof(ICoreWebView2Environment10), (void **)&api)) ||
            FAILED(api->CreateCoreWebView2ControllerOptions(&options)) ||
            FAILED(options->put_IsInPrivateModeEnabled(TRUE)) ||
            FAILED(api->CreateCoreWebView2ControllerWithOptions(host, options, &created)))
            failLater();
        if (options) options->Release();
        if (api) api->Release();
        return S_OK;
    }
} environment;

static void preload(HINSTANCE instance) {
    if (!splash || FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) return;
    initialized = true;
    wchar_t dll[32768], profile[32768];
    DWORD n = GetFullPathNameW(L"app\\native\\WebView2Loader.dll", 32768, dll, nullptr);
    if (!n || n >= 32768) return;
    n = GetFullPathNameW(L"runtime\\.webview2", 32768, profile, nullptr);
    if (!n || n >= 32768 || !folder(L"runtime")) return;
    HMODULE loader = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    if (!loader) return;
    auto entry = GetProcAddress(loader, "CreateCoreWebView2EnvironmentWithOptions");
    decltype(&CreateCoreWebView2EnvironmentWithOptions) create;
    memcpy(&create, &entry, sizeof(create));
    if (!create) return;
    WNDCLASSW cls = {};
    cls.hInstance = instance;
    cls.lpfnWndProc = windowProc;
    cls.lpszClassName = L"StaffTranslatorWindow";
    cls.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    cls.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(101));
    cls.hbrBackground = (HBRUSH)GetStockObject(WHITE_BRUSH);
    if (!RegisterClassW(&cls)) return;
    MONITORINFO info = {};
    info.cbSize = sizeof(info);
    GetMonitorInfoW(MonitorFromWindow(splash, MONITOR_DEFAULTTOPRIMARY), &info);
    RECT r = info.rcWork;
    int w = px(1280), h = px(860);
    if (w > r.right-r.left) w = r.right-r.left;
    if (h > r.bottom-r.top) h = r.bottom-r.top;
    host = CreateWindowW(cls.lpszClassName, product, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                         (r.left+r.right-w)/2, (r.top+r.bottom-h)/2, w, h,
                         nullptr, nullptr, instance, nullptr);
    if (!host) return;
    enabled = true;
    if (FAILED(create(nullptr, profile, nullptr, &environment))) fallback();
}
}
