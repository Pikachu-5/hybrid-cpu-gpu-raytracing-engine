#include <openvino/openvino.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string model_path = "espcn_3x.onnx";
    std::string device = "NPU";
    int warmup = 3;
    int iters = 10;
    bool list_devices = false;
};

void PrintUsage(const char* exe) {
    std::cout
        << "Usage: " << exe << " [options]\n"
        << "  --model <path>     Path to ONNX model (default: espcn_3x.onnx)\n"
        << "  --device <name>    OpenVINO device (default: NPU)\n"
        << "  --warmup <n>       Warmup iterations (default: 3)\n"
        << "  --iters <n>        Timed iterations (default: 10)\n"
        << "  --list-devices     Print available devices and exit\n"
        << "  --help             Show this help\n";
}

std::string ShapeToString(const ov::Shape& shape) {
    std::string out = "{";
    for (size_t i = 0; i < shape.size(); ++i) {
        out += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            out += ", ";
        }
    }
    out += "}";
    return out;
}

size_t ElementCount(const ov::Shape& shape) {
    size_t total = 1;
    for (size_t dim : shape) {
        total *= dim;
    }
    return total;
}

template <typename T>
void FillInput(std::vector<T>& data) {
    for (size_t i = 0; i < data.size(); ++i) {
        float v = static_cast<float>(i % 256) / 255.0f;
        data[i] = static_cast<T>(v);
    }
}

bool ParseArgs(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            options.model_path = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            options.device = argv[++i];
        } else if (arg == "--warmup" && i + 1 < argc) {
            options.warmup = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--iters" && i + 1 < argc) {
            options.iters = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--list-devices") {
            options.list_devices = true;
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return false;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            PrintUsage(argv[0]);
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    if (!ParseArgs(argc, argv, options)) {
        return 1;
    }

    try {
        ov::Core core;
        std::vector<std::string> devices = core.get_available_devices();
        std::cout << "Available devices:";
        for (const auto& device : devices) {
            std::cout << " " << device;
        }
        std::cout << "\n";

        if (options.list_devices) {
            return 0;
        }

        std::cout << "Model: " << options.model_path << "\n";
        std::cout << "Device: " << options.device << "\n";

        std::shared_ptr<ov::Model> model = core.read_model(options.model_path);
        auto input = model->input();
        auto pshape = input.get_partial_shape();
        if (pshape.is_dynamic()) {
            model->reshape(ov::Shape{1, 3, 360, 640});
            input = model->input();
        }

        ov::Shape input_shape = input.get_shape();
        std::cout << "Input shape: " << ShapeToString(input_shape)
                  << " type: " << input.get_element_type().get_type_name() << "\n";

        ov::CompiledModel compiled = core.compile_model(model, options.device);
        ov::InferRequest infer_request = compiled.create_infer_request();

        size_t total = ElementCount(input_shape);
        ov::element::Type input_type = input.get_element_type();

        std::vector<ov::float16> input_data_f16;
        std::vector<float> input_data_f32;
        ov::Tensor input_tensor;

        if (input_type == ov::element::f16) {
            input_data_f16.resize(total);
            FillInput(input_data_f16);
            input_tensor = ov::Tensor(input_type, input_shape, input_data_f16.data());
        } else if (input_type == ov::element::f32) {
            input_data_f32.resize(total);
            FillInput(input_data_f32);
            input_tensor = ov::Tensor(input_type, input_shape, input_data_f32.data());
        } else {
            std::cerr << "Unsupported input element type: "
                      << input_type.get_type_name() << "\n";
            return 1;
        }

        infer_request.set_tensor(input.get_any_name(), input_tensor);

        for (int i = 0; i < options.warmup; ++i) {
            infer_request.infer();
        }

        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < options.iters; ++i) {
            infer_request.infer();
        }
        auto end = std::chrono::steady_clock::now();

        double elapsed_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(end - start).count();
        double avg_ms = elapsed_ms / static_cast<double>(options.iters);
        std::cout << "Average inference: " << avg_ms << " ms"
                  << " (" << (1000.0 / avg_ms) << " fps)\n";

        auto output = compiled.output();
        ov::Tensor output_tensor = infer_request.get_tensor(output.get_any_name());
        ov::Shape output_shape = output_tensor.get_shape();
        std::cout << "Output shape: " << ShapeToString(output_shape)
                  << " type: " << output_tensor.get_element_type().get_type_name() << "\n";

        if (output_shape == ov::Shape{1, 3, 1080, 1920}) {
            std::cout << "Output shape matches expected 3x upscale.\n";
        } else {
            std::cout << "Warning: output shape differs from expected 1x3x1080x1920.\n";
        }

        return 0;
    } catch (const ov::Exception& ex) {
        std::cerr << "OpenVINO error: " << ex.what() << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
    }

    return 1;
}
