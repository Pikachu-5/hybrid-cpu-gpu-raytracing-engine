#ifndef OPENVINO_UPSCALER_H
#define OPENVINO_UPSCALER_H

#include <openvino/openvino.hpp>
#include <vector>
#include <string>
#include <iostream>
#include <chrono>
#include <cmath>
#include <algorithm>

class OpenVINOUpscaler {
public:
    OpenVINOUpscaler() : m_compiled(false), m_use_nn(false) {}

    bool Initialize(const std::string& model_path, const std::string& device_name = "GPU") {
        try {
            std::cout << "[OpenVINO] Initializing Core...\n";
            m_core = ov::Core();
            
            std::cout << "[OpenVINO] Loading model: " << model_path << "\n";
            m_model = m_core.read_model(model_path);

            auto input_layer = m_model->input();
            ov::PartialShape pshape = input_layer.get_partial_shape();
            
            if (pshape.is_dynamic()) {
                std::cout << "[OpenVINO] Reshaping model input to static shape 1x3x360x640...\n";
                m_model->reshape(ov::Shape{1, 3, 360, 640});
            }

            std::cout << "[OpenVINO] Compiling model for device: " << device_name << "...\n";
            auto start = std::chrono::steady_clock::now();
            m_compiled_model = m_core.compile_model(m_model, device_name);
            auto end = std::chrono::steady_clock::now();
            double compile_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(end - start).count();
            std::cout << "[OpenVINO] Model compiled successfully in " << compile_ms << " ms.\n";

            m_infer_request = m_compiled_model.create_infer_request();
            m_compiled = true;

            // Cache input/output names and shapes
            m_input_name = m_model->input().get_any_name();
            m_output_name = m_model->output().get_any_name();

            ov::Shape input_shape = m_model->input().get_shape();
            ov::Shape output_shape = m_model->output().get_shape();

            std::cout << "[OpenVINO] Model Input:  " << m_input_name << " " << ShapeToString(input_shape) << "\n";
            std::cout << "[OpenVINO] Model Output: " << m_output_name << " " << ShapeToString(output_shape) << "\n";

            // Allocate buffers for hybrid rendering
            m_y_buffer.resize(360 * 640);
            m_cb_buffer.resize(360 * 640);
            m_cr_buffer.resize(360 * 640);

            return true;
        } catch (const ov::Exception& ex) {
            std::cerr << "[OpenVINO Error] " << ex.what() << "\n";
        } catch (const std::exception& ex) {
            std::cerr << "[Error] " << ex.what() << "\n";
        }
        return false;
    }

    // Schedules an asynchronous upscaling inference request.
    void UpscaleAsync(float* input_planar_chw, float* output_planar_chw) {
        if (!m_compiled) return;

        try {
            int total_pixels = 360 * 640;
            float* r_in = &input_planar_chw[0 * total_pixels];
            float* g_in = &input_planar_chw[1 * total_pixels];
            float* b_in = &input_planar_chw[2 * total_pixels];

            // Perform YCbCr conversion
            for (int i = 0; i < total_pixels; ++i) {
                float r = r_in[i];
                float g = g_in[i];
                float b = b_in[i];

                float y = 0.299f * r + 0.587f * g + 0.114f * b;
                float cb = -0.1687f * r - 0.3313f * g + 0.5f * b + 0.5f;
                float cr = 0.5f * r - 0.4187f * g - 0.0813f * b + 0.5f;

                // Replicate Y across the 3 input channels of the network in-place
                r_in[i] = y;
                g_in[i] = y;
                b_in[i] = y;

                // Cache low-resolution channels
                m_y_buffer[i] = y;
                m_cb_buffer[i] = cb;
                m_cr_buffer[i] = cr;
            }

            // Only trigger neural network inference if NN mode is enabled
            if (m_use_nn) {
                ov::Tensor input_tensor(ov::element::f32, ov::Shape{1, 3, 360, 640}, input_planar_chw);
                m_infer_request.set_tensor(m_input_name, input_tensor);

                ov::Tensor output_tensor(ov::element::f32, ov::Shape{1, 3, 1080, 1920}, output_planar_chw);
                m_infer_request.set_tensor(m_output_name, output_tensor);

                m_infer_request.start_async();
            }
        } catch (const ov::Exception& ex) {
            std::cerr << "[OpenVINO Run Error] " << ex.what() << "\n";
        }
    }

    // Wait for the async upscale to finish
    void Wait() {
        if (!m_compiled || !m_use_nn) return;
        m_infer_request.wait();
    }

    bool IsCompiled() const { return m_compiled; }

    bool IsNeuralNetworkEnabled() const { return m_use_nn; }
    void SetNeuralNetworkEnabled(bool enable) { m_use_nn = enable; }

    // Performs bilinear upscaling on the chrominance channels (360p -> 1080p),
    // merges it with the super-resolved high-res Y channel, and outputs gamma-corrected BGRA.
    // Rows are independent, so this composites the half-open row range [y_begin, y_end)
    // and callers can split the frame across a thread pool.
    void ConvertHybridToBGRARows(const float* y_plane_1080p, uint32_t* bgra_out,
                                 int width, int height, int y_begin, int y_end) {
        (void)height;
        // High-speed cache-friendly single-pass upscaling and conversion
        for (int y = y_begin; y < y_end; ++y) {
            for (int x = 0; x < width; ++x) {
                float y_val = 0.0f;

                // Bilinear upscale coordinates (360p -> 1080p)
                float src_x = x / 3.0f;
                float src_y = y / 3.0f;

                int x_low = static_cast<int>(src_x);
                int y_low = static_cast<int>(src_y);
                int x_high = std::min(x_low + 1, 639);
                int y_high = std::min(y_low + 1, 359);

                float lx = src_x - x_low;
                float ly = src_y - y_low;

                if (m_use_nn) {
                    // Use Neural Network upscaled Y channel (sharp, but has model's native checkerboard grid artifacts)
                    y_val = y_plane_1080p[y * width + x];
                } else {
                    // Use Smooth High-Definition Bilinear Y upscaling (perfectly smooth, zero blockiness/grid artifacts!)
                    float y00 = m_y_buffer[y_low * 640 + x_low];
                    float y01 = m_y_buffer[y_low * 640 + x_high];
                    float y10 = m_y_buffer[y_high * 640 + x_low];
                    float y11 = m_y_buffer[y_high * 640 + x_high];
                    y_val = (1.0f - ly) * ((1.0f - lx) * y00 + lx * y01) + ly * ((1.0f - lx) * y10 + lx * y11);
                }

                // Bilinear Cb lookup
                float cb00 = m_cb_buffer[y_low * 640 + x_low];
                float cb01 = m_cb_buffer[y_low * 640 + x_high];
                float cb10 = m_cb_buffer[y_high * 640 + x_low];
                float cb11 = m_cb_buffer[y_high * 640 + x_high];
                float cb = (1.0f - ly) * ((1.0f - lx) * cb00 + lx * cb01) + ly * ((1.0f - lx) * cb10 + lx * cb11);

                // Bilinear Cr lookup
                float cr00 = m_cr_buffer[y_low * 640 + x_low];
                float cr01 = m_cr_buffer[y_low * 640 + x_high];
                float cr10 = m_cr_buffer[y_high * 640 + x_low];
                float cr11 = m_cr_buffer[y_high * 640 + x_high];
                float cr = (1.0f - ly) * ((1.0f - lx) * cr00 + lx * cr01) + ly * ((1.0f - lx) * cr10 + lx * cr11);

                // YCbCr to RGB
                float cb_s = cb - 0.5f;
                float cr_s = cr - 0.5f;

                float r_val = y_val + 1.402f * cr_s;
                float g_val = y_val - 0.34414f * cb_s - 0.71414f * cr_s;
                float b_val = y_val + 1.772f * cb_s;

                r_val = std::max(0.0f, std::min(1.0f, r_val));
                g_val = std::max(0.0f, std::min(1.0f, g_val));
                b_val = std::max(0.0f, std::min(1.0f, b_val));

                // Gamma correction (gamma = 2.0 approx)
                r_val = std::sqrt(r_val);
                g_val = std::sqrt(g_val);
                b_val = std::sqrt(b_val);

                uint8_t r = static_cast<uint8_t>(r_val * 255.99f);
                uint8_t g = static_cast<uint8_t>(g_val * 255.99f);
                uint8_t b = static_cast<uint8_t>(b_val * 255.99f);
                uint8_t a = 255;

                bgra_out[y * width + x] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }
    }

    // Whole-frame convenience wrapper (single-threaded).
    void ConvertHybridToBGRA(const float* y_plane_1080p, uint32_t* bgra_out, int width, int height) {
        ConvertHybridToBGRARows(y_plane_1080p, bgra_out, width, height, 0, height);
    }

private:
    ov::Core m_core;
    std::shared_ptr<ov::Model> m_model;
    ov::CompiledModel m_compiled_model;
    ov::InferRequest m_infer_request;
    bool m_compiled;
    bool m_use_nn;

    std::string m_input_name;
    std::string m_output_name;

    // Intermediate buffers (360p)
    std::vector<float> m_y_buffer;
    std::vector<float> m_cb_buffer;
    std::vector<float> m_cr_buffer;

    std::string ShapeToString(const ov::Shape& shape) {
        std::string out = "{";
        for (size_t i = 0; i < shape.size(); ++i) {
            out += std::to_string(shape[i]);
            if (i + 1 < shape.size()) out += ", ";
        }
        out += "}";
        return out;
    }
};

#endif // OPENVINO_UPSCALER_H
