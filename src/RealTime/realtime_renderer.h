#ifndef REALTIME_RENDERER_H
#define REALTIME_RENDERER_H

#include "InOneWeekend/rtweekend.h"
#include "InOneWeekend/hittable_list.h"
#include "InOneWeekend/sphere.h"
#include "InOneWeekend/material.h"

#include "thread_pool.h"
#include <vector>
#include <cmath>
#include <algorithm>
#include <atomic>

class RealTimeCamera {
public:
    double aspect_ratio = 16.0 / 9.0;
    int image_width = 640;
    int image_height = 360;
    int samples_per_pixel = 1;
    int max_depth = 4;

    double vfov = 20.0;
    point3 lookfrom = point3(13, 2, 3);
    point3 lookat = point3(0, 0, 0);
    vec3 vup = vec3(0, 1, 0);

    double defocus_angle = 0.6;
    double focus_dist = 10.0;

    RealTimeCamera() {
        Initialize();
    }

    void Initialize() {
        image_height = int(image_width / aspect_ratio);
        image_height = (image_height < 1) ? 1 : image_height;

        pixel_samples_scale = 1.0 / samples_per_pixel;
        center = lookfrom;

        // Determine viewport dimensions
        auto theta = degrees_to_radians(vfov);
        auto h = std::tan(theta / 2.0);
        auto viewport_height = 2.0 * h * focus_dist;
        auto viewport_width = viewport_height * (double(image_width) / image_height);

        // Calculate the u, v, w unit basis vectors for the camera coordinate frame
        w = unit_vector(lookfrom - lookat);
        u = unit_vector(cross(vup, w));
        v = cross(w, u);

        // Calculate the vectors across the horizontal and down the vertical viewport edges
        vec3 viewport_u = viewport_width * u;
        vec3 viewport_v = viewport_height * -v;

        // Calculate the horizontal and vertical delta vectors from pixel to pixel
        pixel_delta_u = viewport_u / image_width;
        pixel_delta_v = viewport_v / image_height;

        // Calculate the location of the upper left pixel
        auto viewport_upper_left = center - (focus_dist * w) - viewport_u / 2.0 - viewport_v / 2.0;
        pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);

        // Calculate the camera defocus disk basis vectors
        auto defocus_radius = focus_dist * std::tan(degrees_to_radians(defocus_angle / 2.0));
        defocus_disk_u = u * defocus_radius;
        defocus_disk_v = v * defocus_radius;
    }

    ray GetRay(int i, int j) const {
        // Construct a camera ray originating from the defocus disk and directed at a randomly
        // sampled point around the pixel location i, j.
        auto offset = SampleSquare();
        auto pixel_sample = pixel00_loc
                          + ((i + offset.x()) * pixel_delta_u)
                          + ((j + offset.y()) * pixel_delta_v);

        auto ray_origin = (defocus_angle <= 0) ? center : DefocusDiskSample();
        auto ray_direction = pixel_sample - ray_origin;

        return ray(ray_origin, ray_direction);
    }

    vec3 SampleSquare() const {
        return vec3(random_double() - 0.5, random_double() - 0.5, 0);
    }

    point3 DefocusDiskSample() const {
        auto p = random_in_unit_disk();
        return center + (p[0] * defocus_disk_u) + (p[1] * defocus_disk_v);
    }

    color RayColor(const ray& r, int depth, const hittable& world) const {
        if (depth <= 0)
            return color(0, 0, 0);

        hit_record rec;

        // Add small t_min offset to prevent self-intersection acne
        if (world.hit(r, interval(0.001, infinity), rec)) {
            ray scattered;
            color attenuation;
            if (rec.mat->scatter(r, rec, attenuation, scattered))
                return attenuation * RayColor(scattered, depth - 1, world);
            return color(0, 0, 0);
        }

        // Sky gradient background
        vec3 unit_direction = unit_vector(r.direction());
        auto a = 0.5 * (unit_direction.y() + 1.0);
        return (1.0 - a) * color(1.0, 1.0, 1.0) + a * color(0.5, 0.7, 1.0);
    }

    // Renders a single tile of the framebuffer
    void RenderTile(int tx, int ty, int tw, int th, const hittable& world,
                    float* r_plane, float* g_plane, float* b_plane) const {
        int end_x = std::min(tx + tw, image_width);
        int end_y = std::min(ty + th, image_height);

        for (int y = ty; y < end_y; ++y) {
            for (int x = tx; x < end_x; ++x) {
                color pixel_color(0, 0, 0);
                for (int s = 0; s < samples_per_pixel; ++s) {
                    ray r = GetRay(x, y);
                    pixel_color += RayColor(r, max_depth, world);
                }
                pixel_color *= pixel_samples_scale;

                // Clamp to [0, 1]
                float r = static_cast<float>(std::max(0.0, std::min(1.0, pixel_color.x())));
                float g = static_cast<float>(std::max(0.0, std::min(1.0, pixel_color.y())));
                float b = static_cast<float>(std::max(0.0, std::min(1.0, pixel_color.z())));

                // Store in planar format (CHW)
                int idx = y * image_width + x;
                r_plane[idx] = r;
                g_plane[idx] = g;
                b_plane[idx] = b;
            }
        }
    }

private:
    double pixel_samples_scale;
    point3 center;
    point3 pixel00_loc;
    vec3 pixel_delta_u;
    vec3 pixel_delta_v;
    vec3 u, v, w;
    vec3 defocus_disk_u;
    vec3 defocus_disk_v;
};

// Generates the book's final random scene from Peter Shirley's ray tracer
inline hittable_list CreateDefaultScene() {
    hittable_list world;

    auto ground_material = make_shared<lambertian>(color(0.5, 0.5, 0.5));
    world.add(make_shared<sphere>(point3(0, -1000, 0), 1000, ground_material));

    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            auto choose_mat = random_double();
            point3 center(a + 0.9 * random_double(), 0.2, b + 0.9 * random_double());

            if ((center - point3(4, 0.2, 0)).length() > 0.9) {
                shared_ptr<material> sphere_material;

                if (choose_mat < 0.8) {
                    // diffuse
                    auto albedo = color::random() * color::random();
                    sphere_material = make_shared<lambertian>(albedo);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                } else if (choose_mat < 0.95) {
                    // metal
                    auto albedo = color::random(0.5, 1);
                    auto fuzz = random_double(0, 0.5);
                    sphere_material = make_shared<metal>(albedo, fuzz);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                } else {
                    // glass
                    sphere_material = make_shared<dielectric>(1.5);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                }
            }
        }
    }

    auto material1 = make_shared<dielectric>(1.5);
    world.add(make_shared<sphere>(point3(0, 1, 0), 1.0, material1));

    auto material2 = make_shared<lambertian>(color(0.4, 0.2, 0.1));
    world.add(make_shared<sphere>(point3(-4, 1, 0), 1.0, material2));

    auto material3 = make_shared<metal>(color(0.7, 0.6, 0.5), 0.0);
    world.add(make_shared<sphere>(point3(4, 1, 0), 1.0, material3));

    return world;
}

#endif // REALTIME_RENDERER_H
