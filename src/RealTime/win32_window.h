#ifndef WIN32_WINDOW_H
#define WIN32_WINDOW_H

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vector>
#include <string>
#include <iostream>

class Win32Window {
public:
    Win32Window(int width, int height, const std::wstring& title)
        : m_width(width), m_height(height), m_title(title), m_hwnd(nullptr), m_hdc(nullptr) {
        
        m_keys.assign(256, false);
        m_mouse_dx = 0;
        m_mouse_dy = 0;
        m_mouse_captured = false;
        m_mouse_last_x = 0;
        m_mouse_last_y = 0;
        m_should_close = false;

        // Initialize high-precision timer
        QueryPerformanceFrequency(&m_timer_freq);
        QueryPerformanceCounter(&m_time_start);
        m_time_last = m_time_start;
    }

    ~Win32Window() {
        Shutdown();
    }

    bool Initialize() {
        HINSTANCE hInstance = GetModuleHandle(nullptr);

        WNDCLASSEXW wc = {0};
        wc.cbSize = sizeof(WNDCLASSEXW);
        wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
        wc.lpfnWndProc = WindowProc;
        wc.hInstance = hInstance;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.lpszClassName = L"RTWeekendRealTimeWindowClass";

        if (!RegisterClassExW(&wc)) {
            std::cerr << "Failed to register window class\n";
            return false;
        }

        // Calculate actual window size for desired client size
        RECT rect = { 0, 0, m_width, m_height };
        AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);
        int win_width = rect.right - rect.left;
        int win_height = rect.bottom - rect.top;

        m_hwnd = CreateWindowExW(
            0,
            wc.lpszClassName,
            m_title.c_str(),
            WS_OVERLAPPEDWINDOW & ~WS_THICKFRAME & ~WS_MAXIMIZEBOX, // Disable resizing and maximizing for fixed ratio
            CW_USEDEFAULT, CW_USEDEFAULT,
            win_width, win_height,
            nullptr, nullptr,
            hInstance, this
        );

        if (!m_hwnd) {
            std::cerr << "Failed to create window\n";
            return false;
        }

        m_hdc = GetDC(m_hwnd);

        ShowWindow(m_hwnd, SW_SHOW);
        UpdateWindow(m_hwnd);

        return true;
    }

    bool ProcessMessages() {
        MSG msg;
        // Reset mouse deltas for the new frame
        m_mouse_dx = 0;
        m_mouse_dy = 0;

        while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                m_should_close = true;
            }
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }

        return !m_should_close;
    }

    void Present(const std::vector<uint32_t>& bgra_buffer) {
        if (!m_hdc || bgra_buffer.empty()) return;

        BITMAPINFO bmi = {0};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = m_width;
        bmi.bmiHeader.biHeight = -m_height; // Negative height for top-down DIB
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;

        StretchDIBits(
            m_hdc,
            0, 0, m_width, m_height,
            0, 0, m_width, m_height,
            bgra_buffer.data(),
            &bmi,
            DIB_RGB_COLORS,
            SRCCOPY
        );
    }

    // High precision timing
    float UpdateTimeStep() {
        LARGE_INTEGER current;
        QueryPerformanceCounter(&current);
        
        double elapsed = static_cast<double>(current.QuadPart - m_time_last.QuadPart) / m_timer_freq.QuadPart;
        m_time_last = current;
        
        return static_cast<float>(elapsed);
    }

    float GetTotalTime() const {
        LARGE_INTEGER current;
        QueryPerformanceCounter(&current);
        return static_cast<float>(static_cast<double>(current.QuadPart - m_time_start.QuadPart) / m_timer_freq.QuadPart);
    }

    // Input APIs
    bool IsKeyDown(int vk) const {
        if (vk >= 0 && vk < 256) {
            return m_keys[vk];
        }
        return false;
    }

    void GetMouseDelta(int& dx, int& dy) const {
        dx = m_mouse_dx;
        dy = m_mouse_dy;
    }

    bool IsMouseCaptured() const {
        return m_mouse_captured;
    }

    void CaptureMouse(bool capture) {
        if (capture == m_mouse_captured) return;
        m_mouse_captured = capture;
        if (capture) {
            SetCapture(m_hwnd);
            ShowCursor(FALSE);
            RECT rect;
            GetWindowRect(m_hwnd, &rect);
            m_mouse_last_x = (rect.left + rect.right) / 2;
            m_mouse_last_y = (rect.top + rect.bottom) / 2;
            SetCursorPos(m_mouse_last_x, m_mouse_last_y);
        } else {
            ReleaseCapture();
            ShowCursor(TRUE);
        }
    }

    HWND GetHwnd() const { return m_hwnd; }
    int GetWidth() const { return m_width; }
    int GetHeight() const { return m_height; }

private:
    int m_width;
    int m_height;
    std::wstring m_title;
    HWND m_hwnd;
    HDC m_hdc;
    bool m_should_close;

    // Timer variables
    LARGE_INTEGER m_timer_freq;
    LARGE_INTEGER m_time_start;
    LARGE_INTEGER m_time_last;

    // Input state
    std::vector<bool> m_keys;
    mutable int m_mouse_dx;
    mutable int m_mouse_dy;
    bool m_mouse_captured;
    mutable int m_mouse_last_x;
    mutable int m_mouse_last_y;

    void Shutdown() {
        if (m_hdc && m_hwnd) {
            ReleaseDC(m_hwnd, m_hdc);
            m_hdc = nullptr;
        }
        if (m_hwnd) {
            DestroyWindow(m_hwnd);
            m_hwnd = nullptr;
        }
        UnregisterClassW(L"RTWeekendRealTimeWindowClass", GetModuleHandle(nullptr));
    }

    static LRESULT CALLBACK WindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam) {
        Win32Window* window = nullptr;

        if (uMsg == WM_NCCREATE) {
            CREATESTRUCT* create = reinterpret_cast<CREATESTRUCT*>(lParam);
            window = reinterpret_cast<Win32Window*>(create->lpCreateParams);
            window->m_hwnd = hwnd; // Initialize handle early!
            SetWindowLongPtr(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(window));
        } else {
            window = reinterpret_cast<Win32Window*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));
        }

        if (window) {
            return window->HandleMessage(hwnd, uMsg, wParam, lParam);
        }

        return DefWindowProcW(hwnd, uMsg, wParam, lParam);
    }

    LRESULT HandleMessage(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam) {
        switch (uMsg) {
            case WM_CLOSE:
                m_should_close = true;
                return 0;
            case WM_DESTROY:
                PostQuitMessage(0);
                return 0;
            case WM_KEYDOWN:
                if (wParam < 256) m_keys[wParam] = true;
                if (wParam == VK_ESCAPE) {
                    CaptureMouse(!m_mouse_captured);
                }
                return 0;
            case WM_KEYUP:
                if (wParam < 256) m_keys[wParam] = false;
                return 0;
            case WM_LBUTTONDOWN:
                if (!m_mouse_captured) {
                    CaptureMouse(true);
                }
                return 0;
            case WM_INPUT:
                return 0;
            case WM_MOUSEMOVE: {
                if (m_mouse_captured) {
                    int x = LOWORD(lParam);
                    int y = HIWORD(lParam);
                    POINT pt = { x, y };
                    ClientToScreen(hwnd, &pt);

                    m_mouse_dx += pt.x - m_mouse_last_x;
                    m_mouse_dy += pt.y - m_mouse_last_y;

                    // Re-center mouse to avoid hitting screen boundaries
                    RECT rect;
                    GetWindowRect(hwnd, &rect);
                    m_mouse_last_x = (rect.left + rect.right) / 2;
                    m_mouse_last_y = (rect.top + rect.bottom) / 2;
                    SetCursorPos(m_mouse_last_x, m_mouse_last_y);
                }
                return 0;
            }
        }
        return DefWindowProcW(hwnd, uMsg, wParam, lParam);
    }
};

#endif // WIN32_WINDOW_H
