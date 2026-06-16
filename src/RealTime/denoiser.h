#ifndef DENOISER_H
#define DENOISER_H

#include <vector>
#include <cmath>
#include <algorithm>

class Denoiser {
public:
    Denoiser(int width, int height)
        : m_width(width), m_height(height) {
        m_accum_r.assign(width * height, 0.0f);
        m_accum_g.assign(width * height, 0.0f);
        m_accum_b.assign(width * height, 0.0f);
        m_accum_count = 0;
    }

    void ResetAccumulation() {
        m_accum_count = 0;
    }

    // Temporal accumulation for static frame convergence
    void Accumulate(const float* r_in, const float* g_in, const float* b_in,
                    float* r_out, float* g_out, float* b_out) {
        m_accum_count++;
        float weight = 1.0f / static_cast<float>(m_accum_count);

        int total_pixels = m_width * m_height;
        for (int i = 0; i < total_pixels; ++i) {
            m_accum_r[i] += (r_in[i] - m_accum_r[i]) * weight;
            m_accum_g[i] += (g_in[i] - m_accum_g[i]) * weight;
            m_accum_b[i] += (b_in[i] - m_accum_b[i]) * weight;

            r_out[i] = m_accum_r[i];
            g_out[i] = m_accum_g[i];
            b_out[i] = m_accum_b[i];
        }
    }

    // Fast 3x3 edge-preserving bilateral filter for moving frames (very lightweight CPU pass)
    void ApplyBilateralFilter(const float* r_in, const float* g_in, const float* b_in,
                              float* r_out, float* g_out, float* b_out) {
        
        // Spatial Gaussian weights for 3x3 window (dists: center=0, card=1, diag=1.414)
        // Pre-computed exp(-d^2 / (2 * sigma_s^2)) where sigma_s = 1.0
        const float w_spatial_center = 1.0f;
        const float w_spatial_card = 0.6065f; // exp(-0.5)
        const float w_spatial_diag = 0.3678f; // exp(-1.0)

        const float sigma_range_sq_inv = 1.0f / (0.15f * 0.15f * 2.0f); // sigma_r = 0.15

        for (int y = 0; y < m_height; ++y) {
            for (int x = 0; x < m_width; ++x) {
                int idx = y * m_width + x;

                // Handle boundaries
                if (x == 0 || x == m_width - 1 || y == 0 || y == m_height - 1) {
                    r_out[idx] = r_in[idx];
                    g_out[idx] = g_in[idx];
                    b_out[idx] = b_in[idx];
                    continue;
                }

                float center_r = r_in[idx];
                float center_g = g_in[idx];
                float center_b = b_in[idx];

                float sum_r = 0.0f;
                float sum_g = 0.0f;
                float sum_b = 0.0f;
                float sum_w = 0.0f;

                // 3x3 neighbor kernel
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int n_idx = (y + dy) * m_width + (x + dx);
                        
                        float n_r = r_in[n_idx];
                        float n_g = g_in[n_idx];
                        float n_b = b_in[n_idx];

                        // Calculate range distance (Euclidean color distance squared)
                        float dr = n_r - center_r;
                        float dg = n_g - center_g;
                        float db = n_b - center_b;
                        float range_dist_sq = dr*dr + dg*dg + db*db;

                        // Range weight
                        float w_range = expf(-range_dist_sq * sigma_range_sq_inv);

                        // Spatial weight
                        float w_spatial = w_spatial_center;
                        int abs_dx = std::abs(dx);
                        int abs_dy = std::abs(dy);
                        if (abs_dx + abs_dy == 1) {
                            w_spatial = w_spatial_card;
                        } else if (abs_dx + abs_dy == 2) {
                            w_spatial = w_spatial_diag;
                        }

                        float weight = w_spatial * w_range;
                        
                        sum_r += n_r * weight;
                        sum_g += n_g * weight;
                        sum_b += n_b * weight;
                        sum_w += weight;
                    }
                }

                if (sum_w > 0.0f) {
                    r_out[idx] = sum_r / sum_w;
                    g_out[idx] = sum_g / sum_w;
                    b_out[idx] = sum_b / sum_w;
                } else {
                    r_out[idx] = center_r;
                    g_out[idx] = center_g;
                    b_out[idx] = center_b;
                }
            }
        }
    }

    int GetAccumulationCount() const { return m_accum_count; }

private:
    int m_width;
    int m_height;
    std::vector<float> m_accum_r;
    std::vector<float> m_accum_g;
    std::vector<float> m_accum_b;
    int m_accum_count;
};

#endif // DENOISER_H
