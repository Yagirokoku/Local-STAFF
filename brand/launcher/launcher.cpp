// Portable Windows x64 launcher. Build with build.py, never with a shell wrapper.
#define _UNICODE
#include <windows.h>
#include <shellapi.h>
#include <winhttp.h>
#include <bcrypt.h>
#include <stdio.h>
#include "edition.h"

static const wchar_t *python = L"runtime\\python\\python.exe";
static const wchar_t *archive = L"runtime\\.python-download.zip";
static HANDLE child;
static bool check, prepare, console;
static int language;

static PCWSTR tr(PCWSTR en, PCWSTR ru, PCWSTR ja) {
    return language == LANG_RUSSIAN ? ru : language == LANG_JAPANESE ? ja : en;
}
static int fail(int code, PCWSTR message) {
    if (!check && !prepare) MessageBoxW(nullptr, message, product, MB_OK | MB_ICONERROR);
    return code;
}
static bool file(PCWSTR path) {
    DWORD attr = GetFileAttributesW(path);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}
static bool folder(PCWSTR path) {
    return CreateDirectoryW(path, nullptr) || GetLastError() == ERROR_ALREADY_EXISTS;
}
static bool start(PCWSTR exe, PCWSTR args) {
    wchar_t cmd[2048];
    if (swprintf(cmd, 2048, L"\"%ls\" %ls", exe, args) < 0) return false;
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(exe, cmd, nullptr, nullptr, FALSE,
                        console ? 0 : CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) return false;
    CloseHandle(pi.hThread);
    child = pi.hProcess;
    return true;
}
static DWORD finish() {
    DWORD result = 1;
    if (WaitForSingleObject(child, INFINITE) == WAIT_OBJECT_0)
        GetExitCodeProcess(child, &result);
    CloseHandle(child);
    child = nullptr;
    return result;
}
static bool verified() {
    HANDLE f = CreateFileW(archive, GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return false;
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    BYTE buf[65536], digest[32];
    DWORD n;
    bool ok = BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0 &&
              BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) == 0;
    while (ok) {
        ok = ReadFile(f, buf, sizeof(buf), &n, nullptr);
        if (!ok || !n) break;
        ok = BCryptHashData(hash, buf, n, 0) == 0;
    }
    ok = ok && BCryptFinishHash(hash, digest, sizeof(digest), 0) == 0 &&
         !memcmp(digest, expected, sizeof(digest));
    if (hash) BCryptDestroyHash(hash);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    CloseHandle(f);
    return ok;
}
static bool download(const Mirror &url) {
    HINTERNET session = WinHttpOpen(product, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                    nullptr, nullptr, 0);
    if (!session) return false;
    WinHttpSetTimeouts(session, 6000, 7000, 15000, 20000);
    HINTERNET host = WinHttpConnect(session, url.host, INTERNET_DEFAULT_HTTPS_PORT, 0);
    HINTERNET req = host ? WinHttpOpenRequest(host, L"GET", url.path, nullptr, nullptr,
                                               nullptr, WINHTTP_FLAG_SECURE) : nullptr;
    DWORD status = 0, len = sizeof(status);
    DWORD redirects = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    bool ok = req && WinHttpSetOption(req, WINHTTP_OPTION_REDIRECT_POLICY,
              &redirects, sizeof(redirects)) &&
              WinHttpSendRequest(req, nullptr, 0, nullptr, 0, 0, 0) &&
              WinHttpReceiveResponse(req, nullptr) &&
              WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                  nullptr, &status, &len, nullptr) && status == 200;
    if (ok) {
        HANDLE f = CreateFileW(archive, GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        ok = f != INVALID_HANDLE_VALUE;
        BYTE buf[65536];
        DWORD n, written, total = 0;
        while (ok) {
            ok = WinHttpReadData(req, buf, sizeof(buf), &n);
            if (!ok || !n) break;
            total += n;
            ok = total <= 64 * 1024 * 1024 && WriteFile(f, buf, n, &written, nullptr) && written == n;
        }
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
    }
    if (req) WinHttpCloseHandle(req);
    if (host) WinHttpCloseHandle(host);
    WinHttpCloseHandle(session);
    return ok && verified();
}
static int install() {
    if (!folder(L"runtime")) return 11;
    // Only publish an intact interpreter. Leave any existing runtime untouched.
    if (GetFileAttributesW(L"runtime\\python") != INVALID_FILE_ATTRIBUTES) return 14;
    DeleteFileW(archive);
    bool ok = false;
    if (file(pack)) {
        ok = CopyFileW(pack, archive, TRUE) && verified();
    } else {
        for (const auto &url : mirrors) {
            if (download(url)) { ok = true; break; }
            DeleteFileW(archive);
        }
    }
    if (!ok) { DeleteFileW(archive); return 12; }
    wchar_t tar[MAX_PATH], dir[80], args[256], path[160];
    UINT n = GetSystemDirectoryW(tar, MAX_PATH);
    if (!n || n + 9 >= MAX_PATH) return 13;
    wcscat(tar, L"\\tar.exe");
    swprintf(dir, 80, L"runtime\\.python-%lu-%llu", GetCurrentProcessId(), GetTickCount64());
    swprintf(args, 256, L"-xf \"%ls\" -C \"%ls\"", archive, dir);
    ok = CreateDirectoryW(dir, nullptr) && start(tar, args) && finish() == 0;
    DeleteFileW(archive);
    if (!ok) return 13;
    swprintf(path, 160, L"%ls\\%ls._pth", dir, pythonTag);
    HANDLE f = CreateFileW(path, GENERIC_WRITE, 0, nullptr, TRUNCATE_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return 13;
    DWORD count;
    ok = WriteFile(f, paths, sizeof(paths)-1, &count, nullptr) && count == sizeof(paths)-1;
    CloseHandle(f);
    swprintf(path, 160, L"%ls\\python.exe", dir);
    if (!ok || !file(path) || !MoveFileW(dir, L"runtime\\python")) return 13;
    return 0;
}

// Keep a way back to the local UI even if the user closed the browser window.
static HANDLE reopen, quit;
// One window for startup, kept hidden as the receiver for later browser launches.
// Only the splash is topmost. Edge is raised once, then behaves like any other app.
static constexpr UINT EDGE_STARTED = WM_APP + 20, OPEN_WINDOW = WM_APP + 21;
static constexpr PCWSTR splashClass = L"StaffTranslatorSplash";
static HWND splash, browser;
static DWORD edgePid, lastPid;
static ULONGLONG since, edgeSince;
static volatile LONG stage;
static int dpi = 96;
static HFONT titleFont, bodyFont;
static HICON mark;
static int px(int v) { return MulDiv(v, dpi, 96); }

static void roundFill(HDC dc, int x, int y, int w, int h, int radius, COLORREF color) {
    SetDCBrushColor(dc, color);
    RoundRect(dc, x, y, x+w, y+h, radius, radius);
}
static void paintSplash(HWND hwnd) {
    PAINTSTRUCT ps;
    HDC window = BeginPaint(hwnd, &ps);
    RECT rect;
    GetClientRect(hwnd, &rect);
    HDC dc = CreateCompatibleDC(window);
    HBITMAP frame = CreateCompatibleBitmap(window, rect.right, rect.bottom);
    HGDIOBJ old = SelectObject(dc, frame);
    SelectObject(dc, GetStockObject(DC_BRUSH));
    SelectObject(dc, GetStockObject(NULL_PEN));
    SetDCBrushColor(dc, RGB(188,218,204));
    FillRect(dc, &rect, (HBRUSH)GetStockObject(DC_BRUSH));
    roundFill(dc, 1, 1, rect.right-1, rect.bottom-1, px(32), RGB(250,253,251));
    DrawIconEx(dc, px(20), px(20), mark, px(74), px(74), 0, nullptr, DI_NORMAL);
    SetBkMode(dc, TRANSPARENT);
    SelectObject(dc, titleFont);
    SetTextColor(dc, RGB(21,49,39));
    TextOutW(dc, px(106), px(29), product, (int)wcslen(product));
    SelectObject(dc, bodyFont);
    SetTextColor(dc, RGB(70,101,88));
    PCWSTR label;
    switch (InterlockedCompareExchange(&stage, 0, 0)) {
        case 1: label = tr(L"Installing Python…", L"Установка Python…", L"Python をインストール中…"); break;
        case 2: label = tr(L"Preparing the first launch…", L"Подготовка к первому запуску…", L"初回起動の準備中…"); break;
        case 3: label = tr(L"Opening the window…", L"Открываем окно…", L"画面を開いています…"); break;
        default: label = tr(L"Starting the translator…", L"Запускаем переводчик…", L"翻訳アプリを起動中…");
    }
    TextOutW(dc, px(107), px(63), label, (int)wcslen(label));
    int width = rect.right - px(60), bar = px(98);
    roundFill(dc, px(30), px(108), width, px(5), px(5), RGB(218,236,226));
    int phase = (int)((GetTickCount64()-since) % 2000);
    double t = (phase <= 1000 ? phase : 2000-phase) / 1000.0;
    int left = px(30) + (int)((width-bar)*t*t*(3-2*t));
    roundFill(dc, left, px(108), bar, px(5), px(5), RGB(10,157,102));
    BitBlt(window, 0, 0, rect.right, rect.bottom, dc, 0, 0, SRCCOPY);
    SelectObject(dc, old);
    DeleteObject(frame);
    DeleteDC(dc);
    EndPaint(hwnd, &ps);
}
static bool ownedBrowser(HWND hwnd) {
    DWORD pid = 0;
    if (!hwnd || !IsWindowVisible(hwnd) || GetWindow(hwnd, GW_OWNER)) return false;
    GetWindowThreadProcessId(hwnd, &pid);
    if (!pid || (pid != edgePid && pid != lastPid)) return false;
    wchar_t cls[64], title[256];
    return GetClassNameW(hwnd, cls, 64) && !wcscmp(cls, L"Chrome_WidgetWin_1") &&
           GetWindowTextW(hwnd, title, 256) && !wcsncmp(title, product, wcslen(product));
}
static BOOL CALLBACK findBrowser(HWND hwnd, LPARAM) {
    if (!ownedBrowser(hwnd)) return TRUE;
    browser = hwnd;
    return FALSE;
}
static void hideSplash() {
    KillTimer(splash, 1);
    ShowWindow(splash, SW_HIDE);
}
#include "webview.h"

static void presentBrowser() {
    if (IsIconic(browser)) ShowWindowAsync(browser, SW_RESTORE);
    const UINT flags = SWP_NOSIZE | SWP_NOMOVE | SWP_ASYNCWINDOWPOS | SWP_NOACTIVATE;
    SetWindowPos(browser, HWND_TOP, 0, 0, 0, 0, flags);
    SetForegroundWindow(browser);
    hideSplash();
}
static void showSplash() {
    POINT point;
    GetCursorPos(&point);
    MONITORINFO info = {};
    info.cbSize = sizeof(info);
    GetMonitorInfoW(MonitorFromPoint(point, MONITOR_DEFAULTTOPRIMARY), &info);
    RECT r = info.rcWork;
    int w = px(380), h = px(142);
    since = GetTickCount64();
    SetWindowPos(splash, HWND_TOPMOST, (r.left+r.right-w)/2, (r.top+r.bottom-h)/2,
                 w, h, SWP_SHOWWINDOW);
    SetForegroundWindow(splash);
    SetTimer(splash, 1, 32, nullptr);
    UpdateWindow(splash);
}
static void openWindow() {
    if (native::shown) { native::present(); return; }
    if (!splash) { SetEvent(reopen); return; }
    if (IsWindowVisible(splash)) { SetForegroundWindow(splash); return; }
    if (ownedBrowser(browser)) { presentBrowser(); return; }
    browser = nullptr;
    edgePid = 0;
    InterlockedExchange(&stage, 3);
    showSplash();
    SetEvent(reopen);
}
static LRESULT CALLBACK splashProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_ERASEBKGND: return 1;
        case WM_PAINT: paintSplash(hwnd); return 0;
        case WM_CLOSE: hideSplash(); return 0;
        case OPEN_WINDOW: openWindow(); return 0;
        case native::REQUEST: return native::request(wp);
        case native::FAILED_INIT: native::fallback(); return 0;
        case EDGE_STARTED:
            edgePid = (DWORD)wp;
            edgeSince = GetTickCount64();
            InterlockedExchange(&stage, 3);
            if (!edgePid) hideSplash(); // system browser fallback
            else {
                AllowSetForegroundWindow(edgePid);
                SetTimer(hwnd, 1, 32, nullptr);
            }
            return 0;
        case WM_TIMER:
            if (wp == native::WATCHDOG) { native::fallback(); return 0; }
            if (edgePid) {
                EnumWindows(findBrowser, 0);
                if (ownedBrowser(browser)) {
                    GetWindowThreadProcessId(browser, &lastPid);
                    edgePid = 0;
                    presentBrowser();
                    return 0;
                }
                if (GetTickCount64()-edgeSince > 15000) {
                    edgePid = 0;
                    hideSplash();
                    return 0;
                }
            } else if (GetTickCount64()-since > 60000 && (stage == 0 || stage == 3)) {
                hideSplash();
                return 0;
            }
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_DESTROY:
            DeleteObject(titleFont);
            DeleteObject(bodyFont);
            DestroyIcon(mark);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}
static void createSplash(HINSTANCE instance) {
    WNDCLASSW cls = {};
    cls.hInstance = instance;
    cls.lpfnWndProc = splashProc;
    cls.lpszClassName = splashClass;
    cls.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    cls.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(101));
    cls.style = CS_DROPSHADOW;
    if (!RegisterClassW(&cls)) return;
    splash = CreateWindowExW(WS_EX_TOOLWINDOW, splashClass, product, WS_POPUP,
                             0, 0, 0, 0, nullptr, nullptr, instance, nullptr);
    if (!splash) return;
    HDC screen = GetDC(splash);
    dpi = GetDeviceCaps(screen, LOGPIXELSX);
    ReleaseDC(splash, screen);
    titleFont = CreateFontW(-px(25), 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET,
                            0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    bodyFont = CreateFontW(-px(15), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET,
                           0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    mark = (HICON)LoadImageW(instance, MAKEINTRESOURCEW(101), IMAGE_ICON, px(74), px(74), 0);
    SetWindowRgn(splash, CreateRoundRectRgn(0,0,px(380)+1,px(142)+1,px(32),px(32)), FALSE);
    showSplash();
}
static void pumpUntil(HANDLE process) {
    while (MsgWaitForMultipleObjects(1, &process, FALSE, INFINITE, QS_ALLINPUT) == WAIT_OBJECT_0 + 1) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

static NOTIFYICONDATAW icon = {};
static UINT taskbar;
static constexpr UINT_PTR trayClick = 1;
static POINT trayPoint;
static bool clickPending, skipRelease, menuActive;

static void cancelTrayClick(HWND hwnd) {
    KillTimer(hwnd, trayClick);
    clickPending = false;
}
static void showTrayMenu(HWND hwnd) {
    cancelTrayClick(hwnd);
    if (menuActive) return;
    HMENU menu = CreatePopupMenu();
    if (!menu) return;
    menuActive = true;
    AppendMenuW(menu, MF_STRING, 1, tr(L"Open", L"Открыть", L"開く"));
    AppendMenuW(menu, MF_STRING, 2, tr(L"Exit", L"Выйти", L"終了"));
    SetMenuDefaultItem(menu, 1, FALSE);
    SetForegroundWindow(hwnd);
    int cmd = TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                             trayPoint.x, trayPoint.y, 0, hwnd, nullptr);
    PostMessageW(hwnd, WM_NULL, 0, 0);
    DestroyMenu(menu);
    menuActive = false;
    if (cmd == 1) openWindow();
    if (cmd == 2) SetEvent(quit);
}
static LRESULT CALLBACK trayProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_APP + 1) {
        if (menuActive) return 0;
        if (lp == WM_LBUTTONDOWN) skipRelease = false;
        if (lp == WM_LBUTTONDBLCLK) {
            cancelTrayClick(hwnd);
            skipRelease = true;
            openWindow();
        } else if (lp == WM_LBUTTONUP) {
            if (skipRelease) { skipRelease = false; return 0; }
            // Keep the original click position while Windows resolves a double click.
            GetCursorPos(&trayPoint);
            clickPending = true;
            if (!SetTimer(hwnd, trayClick, GetDoubleClickTime(), nullptr)) showTrayMenu(hwnd);
        } else if (lp == WM_RBUTTONUP || lp == WM_CONTEXTMENU || lp == NIN_KEYSELECT) {
            GetCursorPos(&trayPoint);
            showTrayMenu(hwnd);
        }
        return 0;
    }
    if (msg == WM_TIMER && wp == trayClick) {
        if (clickPending) showTrayMenu(hwnd);
        return 0;
    }
    if (msg == WM_CLOSE || msg == WM_ENDSESSION) {
        if (msg == WM_CLOSE || wp) {
            cancelTrayClick(hwnd);
            if (menuActive) EndMenu();
            SetEvent(quit);
        }
        return 0;
    }
    if (taskbar && msg == taskbar) Shell_NotifyIconW(NIM_ADD, &icon);
    return DefWindowProcW(hwnd, msg, wp, lp);
}
static void tray(HINSTANCE instance) {
    WNDCLASSW cls = {};
    cls.lpfnWndProc = trayProc;
    cls.hInstance = instance;
    cls.lpszClassName = L"StaffTranslatorTray";
    if (!RegisterClassW(&cls)) return;
    HWND hwnd = CreateWindowW(cls.lpszClassName, product, WS_POPUP, 0, 0, 0, 0,
                               nullptr, nullptr, instance, nullptr);
    if (!hwnd) return;
    icon.cbSize = sizeof(icon);
    icon.hWnd = hwnd;
    icon.uID = 1;
    icon.uFlags = NIF_ICON | NIF_TIP | NIF_MESSAGE;
    icon.uCallbackMessage = WM_APP + 1;
    icon.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(101));
    wcscpy(icon.szTip, product);
    taskbar = RegisterWindowMessageW(L"TaskbarCreated");
    Shell_NotifyIconW(NIM_ADD, &icon);
    pumpUntil(child);
    Shell_NotifyIconW(NIM_DELETE, &icon);
    DestroyWindow(hwnd);
}

static DWORD WINAPI launch(void *) {
    if (!file(python)) {
        if (check) return 1;
        InterlockedExchange(&stage, 1);
        int err = install();
        if (err) return err;
    }
    if (!file(L"runtime\\python\\Lib\\site-packages\\pip\\__main__.py") || prepare) {
        if (check) return 1;
        InterlockedExchange(&stage, 2);
        if (!start(python, L"-B -X utf8=1 scripts\\prepare_runtime.py") || finish()) return 15;
    }
    if (prepare) return 0;
    InterlockedExchange(&stage, 0);
    if (!start(python, check ? L"-B -X utf8=1 -m app.bootstrap --check" :
                                L"-B -X utf8=1 -m app.bootstrap --launcher")) return 16;
    return 0;
}
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR args, int) {
    language = PRIMARYLANGID(GetUserDefaultUILanguage());
    prepare = !wcscmp(args, L"--prepare");
    check = !wcscmp(args, L"--check");
    console = !wcscmp(args, L"--console");
    if (console && !AttachConsole(ATTACH_PARENT_PROCESS)) AllocConsole();
    wchar_t root[32768];
    DWORD n = GetModuleFileNameW(nullptr, root, 32768);
    if (!n || n >= 32768 || !wcsrchr(root, L'\\')) return 10;
    wcsrchr(root, L'\\')[1] = 0;
    if (!SetCurrentDirectoryW(root) || !file(L"manifest.json") ||
        !file(L"app\\bootstrap.py") || !file(L"scripts\\prepare_runtime.py"))
        return fail(10, tr(L"Copy the entire application folder before starting.",
                           L"Скопируйте всю папку программы вместе с EXE.",
                           L"アプリのフォルダー全体をコピーしてください。"));
    // Both editions share local ports, only one can own the server.
    HANDLE lock = CreateMutexW(nullptr, FALSE, L"Local\\StaffTranslator.Boot.8755");
    if (!lock) return 17;
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        if (check || prepare) return 17;
        HWND ui = FindWindowW(splashClass, nullptr);
        if (ui) {
            DWORD owner = 0;
            GetWindowThreadProcessId(ui, &owner);
            if (owner) AllowSetForegroundWindow(owner);
            PostMessageW(ui, OPEN_WINDOW, 0, 0);
            return 0;
        }
        HANDLE existing = OpenEventW(EVENT_MODIFY_STATE, FALSE, L"Local\\StaffTranslator.Open.8755");
        if (existing) { SetEvent(existing); CloseHandle(existing); }
        return 0;
    }
    if (!check && !prepare) {
        reopen = CreateEventW(nullptr, FALSE, FALSE, L"Local\\StaffTranslator.Open.8755");
        quit = CreateEventW(nullptr, FALSE, FALSE, L"Local\\StaffTranslator.Quit.8755");
        if (!reopen || !quit) return fail(17, tr(L"Cannot initialize launcher.", L"Ошибка инициализации.", L"起動できません。"));
    }
    if (!check && !prepare && !GetEnvironmentVariableW(L"LOCALSTAFF_NO_BROWSER", nullptr, 0))
        createSplash(instance);
    HANDLE worker = CreateThread(nullptr, 0, launch, nullptr, 0, nullptr);
    if (!worker) return 16;
    native::preload(instance);
    pumpUntil(worker);
    DWORD code = 16;
    GetExitCodeThread(worker, &code);
    CloseHandle(worker);
    if (!code && child) {
        if (!check) tray(instance);
        code = finish();
    }
    if (ownedBrowser(browser)) PostMessageW(browser, WM_CLOSE, 0, 0);
    if (native::initialized) {
        native::close();
        CoUninitialize();
    }
    if (splash) DestroyWindow(splash);
    if (reopen) CloseHandle(reopen);
    if (quit) CloseHandle(quit);
    CloseHandle(lock);
    if (!code || check || prepare) return code;
    switch (code) {
    case 11: return fail(code, tr(L"Use a writable folder.", L"Перенесите программу в папку с правом записи.", L"書き込み可能なフォルダーに移動してください。"));
    case 12: return fail(code, tr(L"Python download or verification failed. Check the network and pack folder.", L"Не удалось скачать или проверить Python. Проверьте интернет и папку pack.", L"Python の取得または検証に失敗しました。ネットワークと pack を確認してください。"));
    case 13: return fail(code, tr(L"Cannot unpack Python. Check disk space and Windows tar.exe.", L"Не удалось распаковать Python. Проверьте место на диске и наличие tar.exe в Windows.", L"Python の展開に失敗しました。空き容量と Windows の tar.exe を確認してください。"));
    case 14: return fail(code, tr(L"Incomplete runtime\\python folder. Rename it and try again.", L"Папка runtime\\python неполная. Переименуйте её и повторите запуск.", L"runtime\\python が不完全です。名前を変更して再試行してください。"));
    case 15: return fail(code, tr(L"Cannot install pip. Check the network and the pack folder.", L"Не удалось установить pip. Проверьте интернет и папку pack.", L"pip のインストールに失敗しました。ネットワークと pack を確認してください。"));
    default: return fail(code, tr(L"Startup failed. Run with --console for diagnostics.", L"Ошибка запуска. Для диагностики запустите EXE с параметром --console.", L"起動できません。--console で詳細を確認してください。"));
    }
}
