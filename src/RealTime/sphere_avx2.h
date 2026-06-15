#ifndef SPHERE_AVX2_H
#define SPHERE_AVX2_H

#include "InOneWeekend/rtweekend.h"
#include "InOneWeekend/hittable_list.h"
#include "InOneWeekend/sphere.h"
#include "InOneWeekend/material.h"

#include "geometry_soa.h"
#include <immintrin.h>
#include <cmath>

// Vectorized AVX2 1-ray-8-spheres intersection routine using standard intrinsics for portability (MSVC/GCC/Clang)
inline bool IntersectSphereSoA_AVX2(const ray& r, const SphereSoA& soa, double t_min, double t_max, hit_record& rec) {
    float nearest_t = static_cast<float>(t_max);
    int hit_idx = -1;

    // Broadcast ray origin and direction to 8-wide float vectors
    __m256 ox = _mm256_set1_ps(static_cast<float>(r.origin().x()));
    __m256 oy = _mm256_set1_ps(static_cast<float>(r.origin().y()));
    __m256 oz = _mm256_set1_ps(static_cast<float>(r.origin().z()));

    __m256 dx = _mm256_set1_ps(static_cast<float>(r.direction().x()));
    __m256 dy = _mm256_set1_ps(static_cast<float>(r.direction().y()));
    __m256 dz = _mm256_set1_ps(static_cast<float>(r.direction().z()));

    // Calculate a = direction.length_squared()
    float a_val = static_cast<float>(r.direction().length_squared());
    __m256 a = _mm256_set1_ps(a_val);
    __m256 inv_a = _mm256_set1_ps(1.0f / a_val);

    size_t num_spheres = soa.size();
    for (size_t i = 0; i < num_spheres; i += 8) {
        // Load sphere centers and radii
        __m256 cx = _mm256_loadu_ps(&soa.cx[i]);
        __m256 cy = _mm256_loadu_ps(&soa.cy[i]);
        __m256 cz = _mm256_loadu_ps(&soa.cz[i]);
        __m256 r2 = _mm256_loadu_ps(&soa.r2[i]);

        // Calculate oc = center - ray_origin: ocx = cx - ox
        __m256 ocx = _mm256_sub_ps(cx, ox);
        __m256 ocy = _mm256_sub_ps(cy, oy);
        __m256 ocz = _mm256_sub_ps(cz, oz);

        // Calculate h = dot(direction, oc)
        __m256 h = _mm256_add_ps(_mm256_mul_ps(ocx, dx),
                                 _mm256_add_ps(_mm256_mul_ps(ocy, dy),
                                               _mm256_mul_ps(ocz, dz)));

        // Calculate c = oc.length_squared() - radius^2
        __m256 oc_len2 = _mm256_add_ps(_mm256_mul_ps(ocx, ocx),
                                       _mm256_add_ps(_mm256_mul_ps(ocy, ocy),
                                                     _mm256_mul_ps(ocz, ocz)));
        __m256 c = _mm256_sub_ps(oc_len2, r2);

        // Calculate discriminant = h^2 - a*c
        __m256 disc = _mm256_sub_ps(_mm256_mul_ps(h, h), _mm256_mul_ps(a, c));

        // Compare discriminant >= 0
        __m256 mask = _mm256_cmp_ps(disc, _mm256_setzero_ps(), _CMP_GE_OQ);
        int mask_val = _mm256_movemask_ps(mask);

        if (mask_val == 0) {
            continue; // No spheres hit in this 8-wide block
        }

        // Calculate square root of discriminant
        __m256 sqrtd = _mm256_sqrt_ps(disc);

        // Calculate both roots
        __m256 root1 = _mm256_mul_ps(_mm256_sub_ps(h, sqrtd), inv_a);
        __m256 root2 = _mm256_mul_ps(_mm256_add_ps(h, sqrtd), inv_a);

        alignas(32) float t1[8];
        alignas(32) float t2[8];
        _mm256_store_ps(t1, root1);
        _mm256_store_ps(t2, root2);

        // Resolve hit index and nearest hit
        for (int lane = 0; lane < 8; ++lane) {
            if (mask_val & (1 << lane)) {
                float t = t1[lane];
                if (t > t_min && t < nearest_t) {
                    nearest_t = t;
                    hit_idx = static_cast<int>(i + lane);
                } else {
                    t = t2[lane];
                    if (t > t_min && t < nearest_t) {
                        nearest_t = t;
                        hit_idx = static_cast<int>(i + lane);
                    }
                }
            }
        }
    }

    if (hit_idx != -1) {
        rec.t = nearest_t;
        rec.p = r.at(rec.t);
        point3 center(soa.cx[hit_idx], soa.cy[hit_idx], soa.cz[hit_idx]);
        vec3 outward_normal = (rec.p - center) / soa.r[hit_idx];
        rec.set_face_normal(r, outward_normal);
        rec.mat = soa.materials[hit_idx];
        return true;
    }

    return false;
}

// Scalar fallback intersection routine (for validation or non-AVX2 platforms)
inline bool IntersectSphereSoA_Scalar(const ray& r, const SphereSoA& soa, double t_min, double t_max, hit_record& rec) {
    double nearest_t = t_max;
    int hit_idx = -1;

    double a = r.direction().length_squared();
    size_t num_spheres = soa.size();

    for (size_t i = 0; i < num_spheres; ++i) {
        vec3 center(soa.cx[i], soa.cy[i], soa.cz[i]);
        vec3 oc = center - r.origin();
        double h = dot(r.direction(), oc);
        double c = oc.length_squared() - soa.r2[i];

        double discriminant = h*h - a*c;
        if (discriminant < 0) continue;

        double sqrtd = std::sqrt(discriminant);

        double root = (h - sqrtd) / a;
        if (root <= t_min || root >= nearest_t) {
            root = (h + sqrtd) / a;
            if (root <= t_min || root >= nearest_t) {
                continue;
            }
        }

        nearest_t = root;
        hit_idx = static_cast<int>(i);
    }

    if (hit_idx != -1) {
        rec.t = nearest_t;
        rec.p = r.at(rec.t);
        point3 center(soa.cx[hit_idx], soa.cy[hit_idx], soa.cz[hit_idx]);
        vec3 outward_normal = (rec.p - center) / soa.r[hit_idx];
        rec.set_face_normal(r, outward_normal);
        rec.mat = soa.materials[hit_idx];
        return true;
    }

    return false;
}

#endif // SPHERE_AVX2_H
