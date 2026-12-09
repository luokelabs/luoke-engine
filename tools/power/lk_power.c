// lk-power：不用 sudo，按固定间隔读 Apple 芯片各部分（CPU、GPU、神经引擎、内存……）用掉的能量，一行一个样本写成 JSON。
// 读的是系统的 IOReport「Energy Model」计数器（powermetrics、macmon 读的也是它），不改系统设置，不常驻。
//
//   lk-power --list                         列出能读到的能量通道和单位
//   lk-power --out <文件> [--interval-ms 100] [--for-secs N] [--all]
//                                           一直采到收到 SIGTERM / SIGINT（或满 N 秒），每行：
//                                           {"t": 结束时刻（Unix 秒）, "dt": 秒, "mj": {"cpu": 毫焦, "gpu": …, "ane": …, "dram": …, "memctl": …}}
//                                           按通道名加总：…CPU Energy（各个芯片的 CPU 总和）、GPU Energy、ANE…、DRAM…、DCS… 和 AMCC…（内存控制）。
//                                           --all 每个通道都写（几百个，调试用）。
//
// 编：clang -O2 -mmacosx-version-min=13.0 -o lk-power lk_power.c -framework CoreFoundation -lIOReport
#include <CoreFoundation/CoreFoundation.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *a, CFMutableDictionaryRef channels, CFMutableDictionaryRef *subscribed,
                                                          uint64_t b, CFTypeRef c);
extern CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef sub, CFMutableDictionaryRef channels, CFTypeRef a);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef before, CFDictionaryRef after, CFTypeRef a);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef channel, int32_t index);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef channel);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef channel);

static volatile sig_atomic_t stop = 0;
static void on_signal(int s) { (void)s; stop = 1; }

static double now(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

// 单位换成毫焦
static double to_mj(int64_t v, CFStringRef unit) {
    char u[16] = "";
    if (unit) CFStringGetCString(unit, u, sizeof u, kCFStringEncodingUTF8);
    if (!strcmp(u, "nJ")) return v / 1e6;
    if (!strcmp(u, "uJ") || !strcmp(u, "µJ")) return v / 1e3;
    if (!strcmp(u, "mJ")) return (double)v;
    if (!strcmp(u, "J")) return v * 1e3;
    return -1;   // 不认识的单位：不记
}

static void json_string(FILE *f, CFStringRef s) {
    char buf[256] = "";
    if (s) CFStringGetCString(s, buf, sizeof buf, kCFStringEncodingUTF8);
    fputc('"', f);
    for (char *p = buf; *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', f);
        fputc(*p, f);
    }
    fputc('"', f);
}

// 通道归到哪一项；不归的返回 -1
enum { G_CPU, G_GPU, G_ANE, G_DRAM, G_MEMCTL, G_N };
static const char *group_names[G_N] = {"cpu", "gpu", "ane", "dram", "memctl"};
static int group_of(const char *n) {
    size_t len = strlen(n);
    if (len >= 10 && !strcmp(n + len - 10, "CPU Energy")) return G_CPU;
    if (!strcmp(n, "GPU Energy")) return G_GPU;
    if (!strncmp(n, "ANE", 3)) return G_ANE;
    if (!strncmp(n, "DRAM", 4)) return G_DRAM;
    if (!strncmp(n, "DCS", 3) || !strncmp(n, "AMCC", 4)) return G_MEMCTL;
    return -1;
}

static void write_groups(FILE *f, CFDictionaryRef delta) {
    double sum[G_N] = {0};
    CFArrayRef chans = CFDictionaryGetValue(delta, CFSTR("IOReportChannels"));
    CFIndex n = chans ? CFArrayGetCount(chans) : 0;
    for (CFIndex i = 0; i < n; i++) {
        CFDictionaryRef ch = CFArrayGetValueAtIndex(chans, i);
        char nb[256] = "";
        CFStringRef name = IOReportChannelGetChannelName(ch);
        if (name) CFStringGetCString(name, nb, sizeof nb, kCFStringEncodingUTF8);
        int g = group_of(nb);
        if (g < 0) continue;
        double mj = to_mj(IOReportSimpleGetIntegerValue(ch, 0), IOReportChannelGetUnitLabel(ch));
        if (mj >= 0) sum[g] += mj;
    }
    fputc('{', f);
    for (int g = 0; g < G_N; g++) fprintf(f, "%s\"%s\": %.3f", g ? ", " : "", group_names[g], sum[g]);
    fputc('}', f);
}

// 把一次差值里每个通道的能量写成 {"名字": 毫焦, …}；list 时改成逐行列出名字、单位、归到哪一项
static void write_delta(FILE *f, CFDictionaryRef delta, int list) {
    CFArrayRef chans = CFDictionaryGetValue(delta, CFSTR("IOReportChannels"));
    if (!chans) return;
    CFIndex n = CFArrayGetCount(chans);
    int first = 1;
    if (!list) fputc('{', f);
    for (CFIndex i = 0; i < n; i++) {
        CFDictionaryRef ch = CFArrayGetValueAtIndex(chans, i);
        CFStringRef name = IOReportChannelGetChannelName(ch), unit = IOReportChannelGetUnitLabel(ch);
        int64_t v = IOReportSimpleGetIntegerValue(ch, 0);
        double mj = to_mj(v, unit);
        if (list) {
            char nb[256] = "", ub[16] = "";
            if (name) CFStringGetCString(name, nb, sizeof nb, kCFStringEncodingUTF8);
            if (unit) CFStringGetCString(unit, ub, sizeof ub, kCFStringEncodingUTF8);
            int g = group_of(nb);
            fprintf(f, "%s\t%s\t%lld\t%s\n", nb, ub, (long long)v, g < 0 ? "" : group_names[g]);
            continue;
        }
        if (mj < 0) continue;
        if (!first) fputs(", ", f);
        first = 0;
        json_string(f, name);
        fprintf(f, ": %.3f", mj);
    }
    if (!list) fputc('}', f);
}

int main(int argc, char **argv) {
    const char *out = NULL;
    int interval_ms = 100, list = 0, all = 0;
    double for_secs = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--list")) list = 1;
        else if (!strcmp(argv[i], "--all")) all = 1;
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--interval-ms") && i + 1 < argc) interval_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--for-secs") && i + 1 < argc) for_secs = atof(argv[++i]);
        else {
            fprintf(stderr, "用法：lk-power --list | --out <文件> [--interval-ms 100] [--for-secs N] [--all]\n");
            return 2;
        }
    }
    if (!list && !out) {
        fprintf(stderr, "要 --out <文件> 或 --list\n");
        return 2;
    }
    if (interval_ms < 20) interval_ms = 20;
    CFMutableDictionaryRef chans = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    if (!chans) {
        fprintf(stderr, "读不到 IOReport 的 Energy Model（不是 Apple 芯片，或系统不给）\n");
        return 1;
    }
    CFMutableDictionaryRef subscribed = NULL;
    IOReportSubscriptionRef sub = IOReportCreateSubscription(NULL, chans, &subscribed, 0, NULL);
    if (!sub) {
        fprintf(stderr, "订阅 IOReport 失败\n");
        return 1;
    }
    CFDictionaryRef prev = IOReportCreateSamples(sub, subscribed, NULL);
    double t_prev = now();
    if (list) {
        usleep(500 * 1000);
        CFDictionaryRef cur = IOReportCreateSamples(sub, subscribed, NULL);
        CFDictionaryRef d = IOReportCreateSamplesDelta(prev, cur, NULL);
        printf("通道\t单位\t0.5 秒里的值\t归到\n");
        write_delta(stdout, d, 1);
        return 0;
    }
    FILE *f = fopen(out, "a");
    if (!f) {
        perror(out);
        return 1;
    }
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    double t_end = for_secs > 0 ? t_prev + for_secs : 0;
    while (!stop) {
        usleep(interval_ms * 1000);
        CFDictionaryRef cur = IOReportCreateSamples(sub, subscribed, NULL);
        double t = now();
        CFDictionaryRef d = IOReportCreateSamplesDelta(prev, cur, NULL);
        fprintf(f, "{\"t\": %.4f, \"dt\": %.4f, \"mj\": ", t, t - t_prev);
        if (all) write_delta(f, d, 0);
        else write_groups(f, d);
        fputs("}\n", f);
        fflush(f);
        CFRelease(d);
        CFRelease(prev);
        prev = cur;
        t_prev = t;
        if (t_end && t >= t_end) break;
    }
    fclose(f);
    return 0;
}
