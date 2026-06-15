#ifndef GEOMETRY_SOA_H
#define GEOMETRY_SOA_H

#include "InOneWeekend/rtweekend.h"
#include "InOneWeekend/hittable_list.h"
#include "InOneWeekend/sphere.h"
#include "InOneWeekend/material.h"

#include <vector>
#include <memory>

struct SphereSoA {
    // Aligned vectors for AVX2 loads (32-byte alignment)
    std::vector<float> cx;
    std::vector<float> cy;
    std::vector<float> cz;
    std::vector<float> r;
    std::vector<float> r2;
    std::vector<std::shared_ptr<material>> materials;

    size_t size() const { return cx.size(); }

    void Clear() {
        cx.clear();
        cy.clear();
        cz.clear();
        r.clear();
        r2.clear();
        materials.clear();
    }

    void AddSphere(const point3& center, double radius, std::shared_ptr<material> mat) {
        cx.push_back(static_cast<float>(center.x()));
        cy.push_back(static_cast<float>(center.y()));
        cz.push_back(static_cast<float>(center.z()));
        r.push_back(static_cast<float>(radius));
        r2.push_back(static_cast<float>(radius * radius));
        materials.push_back(mat);
    }
};

// Converts standard hittable_list scene containing spheres into the highly optimized SoA layout
inline SphereSoA PopulateSphereSoA(const hittable_list& world) {
    SphereSoA soa;
    for (const auto& object : world.objects) {
        auto s = std::dynamic_pointer_cast<sphere>(object);
        if (s) {
            soa.AddSphere(s->get_center(), s->get_radius(), s->get_material());
        }
    }
    
    // Pad vectors to a multiple of 8 with dummy spheres far away to prevent out-of-bounds in AVX2 loads
    size_t count = soa.size();
    size_t remainder = count % 8;
    if (remainder > 0) {
        size_t pad = 8 - remainder;
        auto dummy_mat = make_shared<lambertian>(color(0, 0, 0));
        for (size_t i = 0; i < pad; ++i) {
            soa.AddSphere(point3(999999.0, 999999.0, 999999.0), 0.0001, dummy_mat);
        }
    }

    return soa;
}

#endif // GEOMETRY_SOA_H
