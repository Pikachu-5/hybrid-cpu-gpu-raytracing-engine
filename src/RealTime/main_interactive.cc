#include "win32_window.h"
#include "thread_pool.h"
#include "realtime_renderer.h"
#include "geometry_soa.h"
#include "sphere_avx2.h"
#include "denoiser.h"
#include "openvino_upscaler.h"
#include "telemetry.h"

#include <vector>
#include <iostream>
#include <sstream>
#include <future>
#include <chrono>

int main() {
    // 1080p presentation window
    const int output_w = 1920;
    const int output_h = 1080;
    const int render_w = 640;
    const int render_h = 360;

    std::cout << "[RTWeekend] Starting Interactive Ray Tracer...\n";

    // Initialize Win32 Window
    std::wstring title = L"Interactive CPU+GPU Hybrid Ray Tracer - AVX2 & OpenVINO ESPCN 3x";
    Win32Window window(output_w, output_h, title);
    if (!window.Initialize()) {
        std::cerr << "[Error] Failed to initialize window.\n";
        return 1;
    }

    // Initialize OpenVINO Upscaler on GPU
    OpenVINOUpscaler upscaler;
    std::string model_path = "espcn_3x.onnx";
    if (!upscaler.Initialize(model_path, "GPU")) {
        std::cerr << "[Error] OpenVINO GPU initialization failed. Falling back to CPU...\n";
        if (!upscaler.Initialize(model_path, "CPU")) {
            std::cerr << "[Fatal] OpenVINO fallback failed.\n";
            return 1;
        }
    }

    // Create the scene graph and convert to high-performance SoA layout
    std::cout << "[RTWeekend] Creating and optimizing default scene...\n";
    hittable_list world = CreateDefaultScene();
    SphereSoA sphere_soa = PopulateSphereSoA(world);
    std::cout << "[RTWeekend] Scene loaded. Optimized " << sphere_soa.size() << " spheres.\n";

    // Setup RealTime Camera
    RealTimeCamera cam;
    cam.image_width = render_w;
    cam.image_height = render_h;
    cam.samples_per_pixel = 1;
    cam.max_depth = 2; // Low bounce depth for interactive performance
    cam.vfov = 20.0;
    cam.lookfrom = point3(13, 2, 3);
    cam.lookat = point3(0, 0, 0);
    cam.vup = vec3(0, 1, 0);
    cam.defocus_angle = 0.0; // Keep zero for sharper interactive look
    cam.focus_dist = 10.0;
    cam.Initialize();

    // Setup camera look angles (pitch, yaw) based on initial look direction
    vec3 dir = unit_vector(cam.lookat - cam.lookfrom);
    double pitch = asin(dir.y());
    double yaw = atan2(dir.z(), dir.x());

    // Setup Denoiser
    Denoiser denoiser(render_w, render_h);

    // Setup ThreadPool (reserve 2 threads for UI, presentation, and telemetry)
    size_t num_threads = std::max<size_t>(1, std::thread::hardware_concurrency() - 2);
    ThreadPool pool(num_threads);
    std::cout << "[RTWeekend] ThreadPool initialized with " << num_threads << " worker threads.\n";

    // Setup Telemetry
    TelemetrySystem telemetry;
    telemetry.active_workers.store(static_cast<int>(num_threads));
    telemetry.Start();

    // Allocate Double Buffers for Asynchronous Pipeline
    // Input planar CHW float buffers (360p)
    std::vector<float> cpu_render_buf_A(3 * render_w * render_h, 0.0f);
    std::vector<float> cpu_render_buf_B(3 * render_w * render_h, 0.0f);

    // Output planar CHW float buffers (1080p)
    std::vector<float> gpu_upscale_buf_A(3 * output_w * output_h, 0.0f);
    std::vector<float> gpu_upscale_buf_B(3 * output_w * output_h, 0.0f);

    // Packed 1080p BGRA presentation buffer
    std::vector<uint32_t> presentation_buffer(output_w * output_h, 0);

    // Setup tile metrics
    const int tile_size = 16;
    const int num_tiles_x = (render_w + tile_size - 1) / tile_size;
    const int num_tiles_y = (render_h + tile_size - 1) / tile_size;
    const int total_tiles = num_tiles_x * num_tiles_y;

    // Buffer toggles
    bool use_buffer_A = true;
    bool is_first_frame = true;

    // Render loop timings
    auto last_frame_time = std::chrono::steady_clock::now();

    std::cout << "\n=======================================================\n"
              << "Controls:\n"
              << "  - Click on window to Lock Mouse / Enter Look Mode\n"
              << "  - ESC to Release Mouse / Exit Look Mode\n"
              << "  - WASD for camera forward/left/backward/right movement\n"
              << "  - Q/E for camera down/up vertical movement\n"
              << "=======================================================\n\n";

    while (window.ProcessMessages()) {
        float dt = window.UpdateTimeStep();
        auto frame_start = std::chrono::steady_clock::now();

        // 1. Handle Camera Input & Movement
        bool camera_moved = false;
        if (window.IsMouseCaptured()) {
            int mouse_dx = 0, mouse_dy = 0;
            window.GetMouseDelta(mouse_dx, mouse_dy);

            if (mouse_dx != 0 || mouse_dy != 0) {
                const double mouse_sensitivity = 0.0025;
                yaw += mouse_dx * mouse_sensitivity;
                pitch -= mouse_dy * mouse_sensitivity;
                
                // Clamp pitch to prevent camera flips
                pitch = std::max(-1.5, std::min(1.5, pitch));
                camera_moved = true;
            }
        }

        // Handle keyboard upscaler mode toggle ('U' key) with single-press debounce
        static bool u_was_down = false;
        bool u_is_down = window.IsKeyDown('U');
        if (u_is_down && !u_was_down) {
            bool new_state = !upscaler.IsNeuralNetworkEnabled();
            upscaler.SetNeuralNetworkEnabled(new_state);
            std::cout << "[RTWeekend] Mode changed to: " 
                      << (new_state ? "NEURAL NETWORK (GPU-accelerated ESPCN)" : "SMOOTH HIGH-DEFINITION (Bilinear)") 
                      << "\n";
            denoiser.ResetAccumulation(); // Reset progressive rendering to converge cleanly
        }
        u_was_down = u_is_down;

        // Keyboard movement
        vec3 forward(cos(pitch) * cos(yaw), sin(pitch), cos(pitch) * sin(yaw));
        vec3 right = unit_vector(cross(forward, vec3(0, 1, 0)));
        vec3 up = vec3(0, 1, 0);

        float move_speed = 8.0f * dt;
        if (window.IsKeyDown('W')) { cam.lookfrom = cam.lookfrom + forward * move_speed; camera_moved = true; }
        if (window.IsKeyDown('S')) { cam.lookfrom = cam.lookfrom - forward * move_speed; camera_moved = true; }
        if (window.IsKeyDown('D')) { cam.lookfrom = cam.lookfrom + right * move_speed; camera_moved = true; }
        if (window.IsKeyDown('A')) { cam.lookfrom = cam.lookfrom - right * move_speed; camera_moved = true; }
        if (window.IsKeyDown('E')) { cam.lookfrom = cam.lookfrom + up * move_speed; camera_moved = true; }
        if (window.IsKeyDown('Q')) { cam.lookfrom = cam.lookfrom - up * move_speed; camera_moved = true; }

        if (camera_moved) {
            cam.lookat = cam.lookfrom + forward * 10.0;
            cam.Initialize();
            denoiser.ResetAccumulation();
        }

        // Ping-pong double-buffering pointers
        float* current_render_buf = use_buffer_A ? cpu_render_buf_A.data() : cpu_render_buf_B.data();
        float* last_render_buf = use_buffer_A ? cpu_render_buf_B.data() : cpu_render_buf_A.data();
        float* current_upscale_buf = use_buffer_A ? gpu_upscale_buf_A.data() : gpu_upscale_buf_B.data();
        float* last_upscale_buf = use_buffer_A ? gpu_upscale_buf_B.data() : gpu_upscale_buf_A.data();

        // 2. CPU Stage: Multi-threaded Render
        auto render_start = std::chrono::steady_clock::now();
        
        float* r_plane = &current_render_buf[0 * render_w * render_h];
        float* g_plane = &current_render_buf[1 * render_w * render_h];
        float* b_plane = &current_render_buf[2 * render_w * render_h];

        std::atomic<int> next_tile(0);
        std::vector<std::future<void>> render_tasks;
        render_tasks.reserve(num_threads);

        // Track rays cast this frame
        std::atomic<uint64_t> frame_rays(0);

        for (size_t t = 0; t < num_threads; ++t) {
            render_tasks.push_back(pool.Enqueue([&]() {
                while (true) {
                    int tile_idx = next_tile.fetch_add(1);
                    if (tile_idx >= total_tiles) break;

                    int ty = tile_idx / num_tiles_x;
                    int tx = tile_idx % num_tiles_x;

                    int x = tx * tile_size;
                    int y = ty * tile_size;

                    // Render tile using high-speed AVX2 intersection path!
                    int end_x = std::min(x + tile_size, render_w);
                    int end_y = std::min(y + tile_size, render_h);

                    for (int py = y; py < end_y; ++py) {
                        for (int px = x; px < end_x; ++px) {
                            color pixel_color(0, 0, 0);
                            for (int s = 0; s < cam.samples_per_pixel; ++s) {
                                ray r = cam.GetRay(px, py);
                                frame_rays.fetch_add(cam.max_depth); // approx ray depth

                                // Run optimized AVX2 SIMD Ray-Sphere intersection
                                hit_record rec;
                                if (IntersectSphereSoA_AVX2(r, sphere_soa, 0.001, infinity, rec)) {
                                    ray scattered;
                                    color attenuation;
                                    if (rec.mat->scatter(r, rec, attenuation, scattered)) {
                                        // Bounce 1
                                        hit_record rec2;
                                        if (IntersectSphereSoA_AVX2(scattered, sphere_soa, 0.001, infinity, rec2)) {
                                            ray scattered2;
                                            color attenuation2;
                                            if (rec2.mat->scatter(scattered, rec2, attenuation2, scattered2)) {
                                                // Bounce 2 (sky fallback)
                                                vec3 unit_direction = unit_vector(scattered2.direction());
                                                auto a = 0.5 * (unit_direction.y() + 1.0);
                                                pixel_color += attenuation * attenuation2 * ((1.0 - a) * color(1.0, 1.0, 1.0) + a * color(0.5, 0.7, 1.0));
                                            }
                                        } else {
                                            // Sky fallback
                                            vec3 unit_direction = unit_vector(scattered.direction());
                                            auto a = 0.5 * (unit_direction.y() + 1.0);
                                            pixel_color += attenuation * ((1.0 - a) * color(1.0, 1.0, 1.0) + a * color(0.5, 0.7, 1.0));
                                        }
                                    }
                                } else {
                                    // Sky gradient
                                    vec3 unit_direction = unit_vector(r.direction());
                                    auto a = 0.5 * (unit_direction.y() + 1.0);
                                    pixel_color += (1.0 - a) * color(1.0, 1.0, 1.0) + a * color(0.5, 0.7, 1.0);
                                }
                            }

                            // Store in CHW float planes
                            int idx = py * render_w + px;
                            r_plane[idx] = static_cast<float>(pixel_color.x());
                            g_plane[idx] = static_cast<float>(pixel_color.y());
                            b_plane[idx] = static_cast<float>(pixel_color.z());
                        }
                    }
                }
            }));
        }

        // Wait for all rendering threads to finish this frame
        for (auto& task : render_tasks) {
            task.wait();
        }

        telemetry.rays_cast += frame_rays.load();
        auto render_end = std::chrono::steady_clock::now();
        double render_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(render_end - render_start).count();
        telemetry.cpu_render_time_ms.store(static_cast<float>(render_ms));

        // 3. Denoising Stage (In-place on the current float render buffers)
        // If camera is static, progressively accumulate; if moving, run fast 3x3 bilateral filter
        alignas(32) std::vector<float> denoise_buf(3 * render_w * render_h);
        float* db_r = &denoise_buf[0 * render_w * render_h];
        float* db_g = &denoise_buf[1 * render_w * render_h];
        float* db_b = &denoise_buf[2 * render_w * render_h];

        if (camera_moved) {
            denoiser.ApplyBilateralFilter(r_plane, g_plane, b_plane, db_r, db_g, db_b);
            // Copy back to current render buffer
            std::copy(denoise_buf.begin(), denoise_buf.end(), current_render_buf);
        } else {
            denoiser.Accumulate(r_plane, g_plane, b_plane, db_r, db_g, db_b);
            // Copy back to current render buffer
            std::copy(denoise_buf.begin(), denoise_buf.end(), current_render_buf);
        }
        telemetry.accumulation_count.store(denoiser.GetAccumulationCount());

        // 4. Overlapped GPU Stage (OpenVINO Async Upscaling)
        // While the GPU compiles the upscaling for Frame N (last_render_buf -> last_upscale_buf), 
        // we trigger it and wait if necessary to guarantee double buffering sync.
        auto upscale_start = std::chrono::steady_clock::now();
        
        if (!is_first_frame) {
            // Wait for the last frame's GPU upscaling to complete before we swap buffers
            upscaler.Wait();
            
            // Present the completed 1080p buffer from last frame's upscale
            // Using advanced YCbCr Hybrid color-preserving upscaling!
            float* out_y = &last_upscale_buf[0 * output_w * output_h];

            // The composite is a full 1920x1080 pass (12 bilinear taps plus a
            // sqrt per pixel) and used to run serially here, which made it -
            // not the inference - the frame's bottleneck. Rows are independent,
            // so fan them out over the same pool that renders the tiles.
            {
                std::atomic<int> next_band(0);
                const int band_rows = 16;
                const int total_bands = (output_h + band_rows - 1) / band_rows;
                std::vector<std::future<void>> composite_tasks;
                composite_tasks.reserve(num_threads);

                for (size_t t = 0; t < num_threads; ++t) {
                    composite_tasks.push_back(pool.Enqueue([&]() {
                        while (true) {
                            int band = next_band.fetch_add(1);
                            if (band >= total_bands) break;
                            int y0 = band * band_rows;
                            int y1 = std::min(y0 + band_rows, output_h);
                            upscaler.ConvertHybridToBGRARows(
                                out_y, presentation_buffer.data(), output_w, output_h, y0, y1);
                        }
                    }));
                }
                for (auto& task : composite_tasks) task.get();
            }

            window.Present(presentation_buffer);
        }

        // Trigger asynchronous upscaling of the current frame on the GPU
        upscaler.UpscaleAsync(current_render_buf, current_upscale_buf);

        auto upscale_end = std::chrono::steady_clock::now();
        double upscale_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(upscale_end - upscale_start).count();
        telemetry.gpu_upscale_time_ms.store(static_cast<float>(upscale_ms));

        // Mark first frame as processed
        is_first_frame = false;

        // Toggle double buffers
        use_buffer_A = !use_buffer_A;

        // 5. Total Frame Time Logging
        auto frame_end = std::chrono::steady_clock::now();
        double frame_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(frame_end - frame_start).count();
        telemetry.total_frame_time_ms.store(static_cast<float>(frame_ms));
    }

    std::cout << "\n[RTWeekend] Exiting...\n";
    telemetry.Stop();
    return 0;
}
