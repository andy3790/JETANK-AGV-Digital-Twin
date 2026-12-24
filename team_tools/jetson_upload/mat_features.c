/* Fixed-size camera observations. The caller owns every buffer; no heap or model state. */
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

API int mat_marker(const unsigned char *hsv) {
    int counts[5] = {0,0,0,0,0};
    for (int i = 0; i < 28 * 28; ++i, hsv += 3) {
        if (hsv[1] < 74 || hsv[2] < 76) continue;
        int h = hsv[0];
        if (h < 9 || h >= 174) ++counts[0];
        else if (h < 20) ++counts[1];
        else if (h < 39) ++counts[2];
        else if (h >= 40 && h < 89) ++counts[3];
        else if (h >= 104 && h < 141) ++counts[4];
    }
    int best = 0;
    for (int k = 1; k < 5; ++k) if (counts[k] > counts[best]) best = k;
    return counts[best] > 28 ? best : -1;
}

static int dark_pixel(const unsigned char *bgr, unsigned char gray, double level) {
    if (gray >= level) return 0;
    int hi = bgr[0], lo = bgr[0];
    for (int k = 1; k <= 2; ++k) {
        if (bgr[k] > hi) hi = bgr[k];
        if (bgr[k] < lo) lo = bgr[k];
    }
    return hi - lo < 48;
}

API int mat_fork_bands(const unsigned char *bgr, const unsigned char *gray,
                       const float *mask, const int *rows, const double *ref,
                       int n, int *result, int capacity) {
    int sum = 0, used = 0;
    for (int j = 0; j < n; ++j)
        for (int x = 0; x < 224; x += 12) sum += gray[j*224+x];
    double level = (double)sum / (n*19) * .66;
    if (level < 42.) level = 42.;
    if (level > 96.) level = 96.;
    for (int j = 0; j < n; ++j) {
        int prior_end = -224, prior_center = -448, start = -1;
        for (int x = 0; x <= 224; ++x) {
            int at = j*224+x;
            if (x < 224 && dark_pixel(bgr+3*at,gray[at],level)) {
                if (start < 0) start = x;
                continue;
            }
            if (start < 0) continue;
            int first = start, width = x-start;
            start = -1;
            if (width < 3 || width > 69) continue;
            int center = first+x-1; /* doubled center preserves half pixels */
            int pix = (rows[j]/4)*56 + center/8;
            if (mask[3136+pix] <= .42f && mask[6272+pix] <= .42f) continue;
            if (first-prior_end >= 3 && center-prior_center >= 26 && center-prior_center <= 208) {
                double dl = .5*prior_center-ref[j], dr = .5*center-ref[j];
                if (((dl >= -16. && dl <= 16.) || (dr >= -16. && dr <= 16.)) && used < capacity) {
                    result[3*used] = rows[j];
                    result[3*used+1] = prior_center;
                    result[3*used+2] = center;
                    ++used;
                }
            }
            prior_end = x;
            prior_center = center;
        }
    }
    return used;
}


/* The camera has 19 horizontal samples and at most 75 runs of width >= 2 per row.
   Store predecessor indices to preserve candidate order without copying every path. */
struct TraceNode {
    double score, x;
    int row, first_row, parent, length;
};

static double magnitude(double value) {
    return value < 0. ? -value : value;
}

static float row_mean(const float *values, int length) {
    /* NumPy's contiguous float32 add reduction uses eight accumulators at these widths. */
    float total = -0.f;
    int i = 0;
    if (length >= 8) {
        float partial[8];
        for (int lane = 0; lane < 8; ++lane) partial[lane] = values[lane];
        for (i = 8; i + 8 <= length; i += 8)
            for (int lane = 0; lane < 8; ++lane) partial[lane] += values[i+lane];
        total = ((partial[0]+partial[1])+(partial[2]+partial[3]))
              + ((partial[4]+partial[5])+(partial[6]+partial[7]));
    }
    for (; i < length; ++i) total += values[i];
    return total / (float)length;
}

API int mat_trace(const unsigned char *keep, const float *outer, const double *history,
                  int previous_points, int *result) {
    struct TraceNode nodes[19*75];
    int offsets[19], count = 0, winner = -1;
    double winner_score = 0.;
    for (int r = 0; r < 19; ++r) {
        int row = 216 - 10*r, begin = -1;
        offsets[r] = count;
        double prior_x = 112., scale = 100., nearest = 1.e30;
        for (int h = 0; h < previous_points; ++h) {
            double distance = magnitude(history[2*h+1] - row);
            if (distance < nearest && distance <= 15.) {
                nearest = distance; prior_x = history[2*h]; scale = 25.;
            }
        }
        for (int x = 0; x <= 224; ++x) {
            int index = row*224 + x;
            if (x < 224 && keep[index-224]+keep[index]+keep[index+224] >= 2) {
                if (begin < 0) begin = x;
                continue;
            }
            if (begin < 0) continue;
            int first = begin, width = x - begin;
            begin = -1;
            if (width < 2 || width > 82) continue;
            double center = .5*(first+x-1);
            double prior = magnitude(center-prior_x)/scale;
            double ink = outer ? row_mean(outer+row*224+first, width) : 0.;
            double quality = 1. + 1.7*ink - (prior < 4. ? prior : 4.)*.3;
            int parent = -1;
            double best = quality;
            for (int k = offsets[r < 3 ? 0 : r-3]; k < offsets[r]; ++k) {
                const struct TraceNode *last = &nodes[k];
                int dy = last->row-row;
                double dx = center-last->x;
                if (magnitude(dx) > 2.4*dy+7.) continue;
                double slope = 0.;
                if (last->parent >= 0) {
                    const struct TraceNode *before = &nodes[last->parent];
                    slope = (last->x-before->x)/(before->row-last->row);
                }
                double bend = magnitude(dx/dy-slope);
                double candidate = last->score+quality+.8-(bend < 3. ? bend : 3.)*.48
                                 -(dy/10.-1.)*.65;
                if (candidate > best) { best = candidate; parent = k; }
            }
            if (count >= 19*75) return -1;
            int length = parent < 0 ? 1 : nodes[parent].length+1;
            int first_row = parent < 0 ? row : nodes[parent].first_row;
            nodes[count] = (struct TraceNode){best,center,row,first_row,parent,length};
            double final = best+first_row/65.;
            if (length >= 3 && first_row >= 116 && first_row-row >= 20
                    && (winner < 0 || final > winner_score)) {
                winner_score = final; winner = count;
            }
            ++count;
        }
    }
    if (winner < 0) return 0;
    int length = nodes[winner].length;
    for (int j = length-1; j >= 0; --j) {
        result[2*j] = (int)(nodes[winner].x*2.);
        result[2*j+1] = nodes[winner].row;
        winner = nodes[winner].parent;
    }
    return length;
}


static int rounded_division(int numerator, int denominator) {
    int q = numerator / denominator, twice = 2*(numerator % denominator);
    return q + (twice > denominator || (twice == denominator && (q&1)));
}

static unsigned char block_mean(unsigned int sum) {
    unsigned int q = sum >> 6, rem = sum & 63U;
    return (unsigned char)(q + (rem > 32U || (rem == 32U && (q & 1U))));
}

/* Same 8x8 area average and 8-bit OpenCV HSV quantization as the reference marker. */
API int mat_marker_bgr(const unsigned char *bgr) {
    int counts[5] = {0,0,0,0,0};
    for (int y = 0; y < 224; y += 8) {
        unsigned int sums[28][3] = {{0}};
        for (int dy = 0; dy < 8; ++dy) {
            const unsigned char *row = bgr + (y+dy)*224*3;
            for (int block = 0; block < 28; ++block) {
                unsigned int b = 0, g = 0, r = 0;
                for (int dx = 0; dx < 8; ++dx, row += 3) {
                    b += row[0]; g += row[1]; r += row[2];
                }
                sums[block][0] += b; sums[block][1] += g; sums[block][2] += r;
            }
        }
        for (int block = 0; block < 28; ++block) {
            int b = block_mean(sums[block][0]), g = block_mean(sums[block][1]), r = block_mean(sums[block][2]);
            int hi = r > g ? r : g, lo = r < g ? r : g;
            if (b > hi) hi = b;
            if (b < lo) lo = b;
            int d = hi-lo;
            if (hi < 76 || ((d*rounded_division(255*4096,hi)+2048)>>12) < 74) continue;
            int h = (hi == r) ? g-b : (hi == g) ? b-r+2*d : r-g+4*d;
            h = (h*rounded_division(180*4096,6*d)+2048) >> 12;
            if (h < 0) h += 180;
            if (h < 9 || h >= 174) ++counts[0];
            else if (h < 20) ++counts[1];
            else if (h < 39) ++counts[2];
            else if (h >= 40 && h < 89) ++counts[3];
            else if (h >= 104 && h < 141) ++counts[4];
        }
    }
    int best = 0;
    for (int k = 1; k < 5; ++k) if (counts[k] > counts[best]) best = k;
    return counts[best] > 28 ? best : -1;
}
