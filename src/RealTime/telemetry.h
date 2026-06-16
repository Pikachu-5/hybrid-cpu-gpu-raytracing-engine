#ifndef TELEMETRY_H
#define TELEMETRY_H

#include <atomic>
#include <thread>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <string>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

class TelemetrySystem {
public:
    std::atomic<uint64_t> rays_cast;
    std::atomic<float> cpu_render_time_ms;
    std::atomic<float> gpu_upscale_time_ms;
    std::atomic<float> total_frame_time_ms;
    std::atomic<int> active_workers;
    std::atomic<int> accumulation_count;

    TelemetrySystem()
        : rays_cast(0)
        , cpu_render_time_ms(0.0f)
        , gpu_upscale_time_ms(0.0f)
        , total_frame_time_ms(0.0f)
        , active_workers(0)
        , accumulation_count(0)
        , m_stop(false) {}

    ~TelemetrySystem() {
        Stop();
    }

    void Start() {
        m_stop = false;
        m_thread = std::thread([this] {
            // Set thread priority to low to avoid P-core contention
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);

            auto last_time = std::chrono::steady_clock::now();
            uint64_t last_rays = 0;

            std::cout << "\n=================== TELEMETRY ACTIVE ===================\n";
            
            while (!m_stop) {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                
                auto current_time = std::chrono::steady_clock::now();
                double elapsed_sec = std::chrono::duration_cast<std::chrono::duration<double>>(current_time - last_time).count();
                last_time = current_time;

                uint64_t current_rays = rays_cast.load();
                uint64_t delta_rays = current_rays - last_rays;
                last_rays = current_rays;

                double mrays_per_sec = (delta_rays / 1000000.0) / elapsed_sec;
                float cpu_ms = cpu_render_time_ms.load();
                float gpu_ms = gpu_upscale_time_ms.load();
                float frame_ms = total_frame_time_ms.load();
                float fps = frame_ms > 0.0f ? 1000.0f / frame_ms : 0.0f;
                int accum = accumulation_count.load();
                int threads = active_workers.load();

                // Stable premium single-line console output
                std::cout << "\r[Telemetry] Threads: " << threads 
                          << " | CPU Render: " << std::fixed << std::setprecision(1) << cpu_ms << "ms"
                          << " | GPU Upscale: " << gpu_ms << "ms"
                          << " | Frame: " << frame_ms << "ms (" << std::setprecision(0) << fps << " FPS)"
                          << " | Perf: " << std::setprecision(2) << mrays_per_sec << " MRays/s"
                          << " | Accum: " << accum << "   " << std::flush;
            }
            std::cout << "\n================== TELEMETRY STOPPED ===================\n";
        });
    }

    void Stop() {
        m_stop = true;
        if (m_thread.joinable()) {
            m_thread.join();
        }
    }

private:
    std::thread m_thread;
    std::atomic<bool> m_stop;
};

#endif // TELEMETRY_H
