#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/qos.h>

typedef struct WpeMacDisplayInfo {
    uint32_t display_id;
    int32_t x;
    int32_t y;
    uint32_t width;
    uint32_t height;
    uint32_t physical_width;
    uint32_t physical_height;
    float backing_scale;
    float refresh_hz;
    int32_t is_main;
    char name[128];
} WpeMacDisplayInfo;

typedef struct WpeMacPowerState {
    int32_t on_battery;
    int32_t low_power_mode;
    int32_t thermal_state; /* 0=nominal, 1=fair, 2=serious, 3=critical */
    int32_t display_asleep;
    int32_t screen_locked;
    int32_t screens_changed;
    int32_t occlusion_dirty;
} WpeMacPowerState;

typedef struct WpeMacCursorState {
    uint32_t display_id;
    float u;
    float v;
    int32_t left_down;
    int32_t valid;
} WpeMacCursorState;

/* Scaling modes matching wpe_core::ScalingMode */
#define WPE_SCALE_FILL    0
#define WPE_SCALE_FIT     1
#define WPE_SCALE_STRETCH 2
#define WPE_SCALE_DEFAULT 3

/* Layer levels */
#define WPE_LAYER_BACKGROUND 0
#define WPE_LAYER_BOTTOM     1
#define WPE_LAYER_TOP        2
#define WPE_LAYER_OVERLAY    3

/* --------------------------------------------------------------------------
 * Global AppKit / Workspace / Power / Thermal observer
 * -------------------------------------------------------------------------- */

@interface WpeMacObserver : NSObject
@property (atomic, assign) BOOL onBattery;
@property (atomic, assign) BOOL lowPowerMode;
@property (atomic, assign) NSInteger thermalState;
@property (atomic, assign) BOOL screensAsleep;
@property (atomic, assign) BOOL systemAsleep;
@property (atomic, assign) BOOL sessionInactive;
@property (atomic, assign) BOOL screenLocked;
@property (atomic, assign) BOOL screensChanged;
@property (atomic, assign) BOOL occlusionDirty;
- (void)refreshPowerSource;
@end

static WpeMacObserver *g_observer = nil;
static CFRunLoopSourceRef g_power_source_rl = NULL;
static BOOL g_app_initialized = NO;

static void power_source_callback(void *context) {
    (void)context;
    if (g_observer) {
        [g_observer refreshPowerSource];
    }
}

@implementation WpeMacObserver

- (instancetype)init {
    self = [super init];
    if (self) {
        NSProcessInfo *pi = [NSProcessInfo processInfo];
        _lowPowerMode = pi.lowPowerModeEnabled;
        _thermalState = (NSInteger)pi.thermalState;
        _screensAsleep = NO;
        _systemAsleep = NO;
        _sessionInactive = NO;
        _screenLocked = NO;
        _screensChanged = NO;
        _occlusionDirty = YES;
        [self refreshPowerSource];

        NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
        [nc addObserver:self
               selector:@selector(onScreensChanged:)
                   name:NSApplicationDidChangeScreenParametersNotification
                 object:nil];
        [nc addObserver:self
               selector:@selector(onPowerStateChanged:)
                   name:NSProcessInfoPowerStateDidChangeNotification
                 object:nil];
        [nc addObserver:self
               selector:@selector(onThermalStateChanged:)
                   name:NSProcessInfoThermalStateDidChangeNotification
                 object:nil];

        NSNotificationCenter *ws = [[NSWorkspace sharedWorkspace] notificationCenter];
        [ws addObserver:self selector:@selector(onScreensDidSleep:) name:NSWorkspaceScreensDidSleepNotification object:nil];
        [ws addObserver:self selector:@selector(onScreensDidWake:) name:NSWorkspaceScreensDidWakeNotification object:nil];
        [ws addObserver:self selector:@selector(onWillSleep:) name:NSWorkspaceWillSleepNotification object:nil];
        [ws addObserver:self selector:@selector(onDidWake:) name:NSWorkspaceDidWakeNotification object:nil];
        [ws addObserver:self selector:@selector(onSessionResign:) name:NSWorkspaceSessionDidResignActiveNotification object:nil];
        [ws addObserver:self selector:@selector(onSessionBecome:) name:NSWorkspaceSessionDidBecomeActiveNotification object:nil];
        [ws addObserver:self selector:@selector(onSpaceOrAppChanged:) name:NSWorkspaceActiveSpaceDidChangeNotification object:nil];
        [ws addObserver:self selector:@selector(onSpaceOrAppChanged:) name:NSWorkspaceDidActivateApplicationNotification object:nil];

        NSDistributedNotificationCenter *dnc = [NSDistributedNotificationCenter defaultCenter];
        [dnc addObserver:self selector:@selector(onScreenLocked:) name:@"com.apple.screenIsLocked" object:nil];
        [dnc addObserver:self selector:@selector(onScreenUnlocked:) name:@"com.apple.screenIsUnlocked" object:nil];

        g_power_source_rl = IOPSNotificationCreateRunLoopSource(power_source_callback, NULL);
        if (g_power_source_rl) {
            CFRunLoopAddSource(CFRunLoopGetMain(), g_power_source_rl, kCFRunLoopCommonModes);
        }
    }
    return self;
}

- (void)dealloc {
    [[NSNotificationCenter defaultCenter] removeObserver:self];
    [[[NSWorkspace sharedWorkspace] notificationCenter] removeObserver:self];
    [[NSDistributedNotificationCenter defaultCenter] removeObserver:self];
    if (g_power_source_rl) {
        CFRunLoopRemoveSource(CFRunLoopGetMain(), g_power_source_rl, kCFRunLoopCommonModes);
        CFRelease(g_power_source_rl);
        g_power_source_rl = NULL;
    }
}

- (void)refreshPowerSource {
    CFTypeRef info = IOPSCopyPowerSourcesInfo();
    if (!info) {
        self.onBattery = NO;
        return;
    }
    CFStringRef srcType = IOPSGetProvidingPowerSourceType(info);
    BOOL battery = NO;
    if (srcType && CFStringCompare(srcType, CFSTR(kIOPSBatteryPowerValue), 0) == kCFCompareEqualTo) {
        battery = YES;
    }
    CFRelease(info);
    self.onBattery = battery;
}

- (void)onScreensChanged:(NSNotification *)n { (void)n; self.screensChanged = YES; self.occlusionDirty = YES; }
- (void)onPowerStateChanged:(NSNotification *)n { (void)n; self.lowPowerMode = [NSProcessInfo processInfo].lowPowerModeEnabled; }
- (void)onThermalStateChanged:(NSNotification *)n { (void)n; self.thermalState = (NSInteger)[NSProcessInfo processInfo].thermalState; }
- (void)onScreensDidSleep:(NSNotification *)n { (void)n; self.screensAsleep = YES; }
- (void)onScreensDidWake:(NSNotification *)n { (void)n; self.screensAsleep = NO; self.occlusionDirty = YES; }
- (void)onWillSleep:(NSNotification *)n { (void)n; self.systemAsleep = YES; }
- (void)onDidWake:(NSNotification *)n { (void)n; self.systemAsleep = NO; self.occlusionDirty = YES; }
- (void)onSessionResign:(NSNotification *)n { (void)n; self.sessionInactive = YES; }
- (void)onSessionBecome:(NSNotification *)n { (void)n; self.sessionInactive = NO; self.occlusionDirty = YES; }
- (void)onScreenLocked:(NSNotification *)n { (void)n; self.screenLocked = YES; }
- (void)onScreenUnlocked:(NSNotification *)n { (void)n; self.screenLocked = NO; self.occlusionDirty = YES; }
- (void)onSpaceOrAppChanged:(NSNotification *)n { (void)n; self.occlusionDirty = YES; }

@end

/* --------------------------------------------------------------------------
 * Initialization & QoS
 * -------------------------------------------------------------------------- */

int32_t wpe_mac_init(void) {
    @autoreleasepool {
        if (!g_app_initialized) {
            NSApplication *app = [NSApplication sharedApplication];
            [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
            [app finishLaunching];
            g_observer = [[WpeMacObserver alloc] init];
            g_app_initialized = YES;
        }
        return 0;
    }
}

void wpe_mac_set_efficiency_qos(void) {
    /* Keep wallpaper animation/decode scheduled on Apple Silicon Efficiency (E) cores */
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
}

void wpe_mac_pump_events(double timeout_sec) {
    @autoreleasepool {
        if (timeout_sec < 0.0) {
            timeout_sec = 0.0;
        }
        NSDate *limit = (timeout_sec > 0.0)
            ? [NSDate dateWithTimeIntervalSinceNow:timeout_sec]
            : [NSDate distantPast];

        /* Block efficiently in mach_msg until first event or deadline (0% busy-spin). */
        NSEvent *ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                         untilDate:limit
                                            inMode:NSDefaultRunLoopMode
                                           dequeue:YES];
        if (ev) {
            [NSApp sendEvent:ev];
            /* Drain any additional immediately pending events without waiting. */
            while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                            untilDate:[NSDate distantPast]
                                               inMode:NSDefaultRunLoopMode
                                              dequeue:YES]) != nil) {
                [NSApp sendEvent:ev];
            }
        }
    }
}

/* --------------------------------------------------------------------------
 * Display Enumeration & Cursor Mapping
 * -------------------------------------------------------------------------- */

static uint32_t screen_display_id(NSScreen *screen) {
    NSDictionary *desc = [screen deviceDescription];
    NSNumber *num = desc[@"NSScreenNumber"];
    return num ? (uint32_t)[num unsignedIntValue] : 0;
}

static float display_refresh_hz(CGDirectDisplayID did) {
    CGDisplayModeRef mode = CGDisplayCopyDisplayMode(did);
    if (!mode) {
        return 60.0f;
    }
    double rate = CGDisplayModeGetRefreshRate(mode);
    CGDisplayModeRelease(mode);
    if (rate >= 1.0 && rate <= 480.0) {
        return (float)rate;
    }
    return 60.0f;
}

int32_t wpe_mac_get_displays(WpeMacDisplayInfo *out_buf, int32_t max_count) {
    @autoreleasepool {
        NSArray<NSScreen *> *screens = [NSScreen screens];
        if (!screens || screens.count == 0) {
            return 0;
        }
        int32_t count = (int32_t)screens.count;
        if (!out_buf || max_count <= 0) {
            return count;
        }
        if (count > max_count) {
            count = max_count;
        }
        CGDirectDisplayID main_id = CGMainDisplayID();
        for (int32_t i = 0; i < count; i++) {
            NSScreen *s = screens[(NSUInteger)i];
            WpeMacDisplayInfo *dst = &out_buf[i];
            memset(dst, 0, sizeof(*dst));

            uint32_t did = screen_display_id(s);
            NSRect frame = [s frame];
            CGFloat scale = [s backingScaleFactor];
            if (scale < 1.0) scale = 1.0;

            dst->display_id = did;
            dst->x = (int32_t)llround(frame.origin.x);
            dst->y = (int32_t)llround(frame.origin.y);
            dst->width = (uint32_t)llround(frame.size.width);
            dst->height = (uint32_t)llround(frame.size.height);
            dst->backing_scale = (float)scale;
            dst->physical_width = (uint32_t)llround(frame.size.width * scale);
            dst->physical_height = (uint32_t)llround(frame.size.height * scale);
            dst->refresh_hz = display_refresh_hz((CGDirectDisplayID)did);
            dst->is_main = (did == main_id) ? 1 : 0;

            NSString *lname = nil;
            if ([s respondsToSelector:@selector(localizedName)]) {
                lname = [s localizedName];
            }
            const char *cname = (lname && lname.length > 0) ? [lname UTF8String] : NULL;
            if (cname && cname[0] != '\0') {
                snprintf(dst->name, sizeof(dst->name), "%s", cname);
            } else {
                snprintf(dst->name, sizeof(dst->name), "display-%u", did);
            }
        }
        return count;
    }
}

void wpe_mac_get_power_state(WpeMacPowerState *out_state, int32_t consume_flags) {
    if (!out_state) return;
    memset(out_state, 0, sizeof(*out_state));
    if (!g_observer) return;

    out_state->on_battery = g_observer.onBattery ? 1 : 0;
    out_state->low_power_mode = g_observer.lowPowerMode ? 1 : 0;
    out_state->thermal_state = (int32_t)g_observer.thermalState;
    out_state->display_asleep = (g_observer.screensAsleep || g_observer.systemAsleep || g_observer.sessionInactive) ? 1 : 0;
    out_state->screen_locked = g_observer.screenLocked ? 1 : 0;
    out_state->screens_changed = g_observer.screensChanged ? 1 : 0;
    out_state->occlusion_dirty = g_observer.occlusionDirty ? 1 : 0;
    if (consume_flags) {
        g_observer.screensChanged = NO;
        g_observer.occlusionDirty = NO;
    }
}

void wpe_mac_get_cursor(WpeMacCursorState *out_cursor) {
    if (!out_cursor) return;
    memset(out_cursor, 0, sizeof(*out_cursor));
    @autoreleasepool {
        NSPoint loc = [NSEvent mouseLocation];
        NSUInteger buttons = [NSEvent pressedMouseButtons];
        out_cursor->left_down = (buttons & 1u) ? 1 : 0;

        NSArray<NSScreen *> *screens = [NSScreen screens];
        for (NSScreen *s in screens) {
            NSRect f = [s frame];
            if (loc.x >= f.origin.x && loc.x <= f.origin.x + f.size.width &&
                loc.y >= f.origin.y && loc.y <= f.origin.y + f.size.height) {
                double u = (f.size.width > 0.0) ? ((loc.x - f.origin.x) / f.size.width) : 0.5;
                double v = (f.size.height > 0.0) ? (1.0 - (loc.y - f.origin.y) / f.size.height) : 0.5;
                if (u < 0.0) u = 0.0; else if (u > 1.0) u = 1.0;
                if (v < 0.0) v = 0.0; else if (v > 1.0) v = 1.0;
                out_cursor->display_id = screen_display_id(s);
                out_cursor->u = (float)u;
                out_cursor->v = (float)v;
                out_cursor->valid = 1;
                return;
            }
        }
    }
}

/* --------------------------------------------------------------------------
 * Per-Display Window Occlusion Detection (Fullscreen Spaces & Maximized Apps)
 * -------------------------------------------------------------------------- */

int32_t wpe_mac_check_occluded_displays(const uint32_t *display_ids,
                                        int32_t *out_occluded,
                                        int32_t count) {
    if (!display_ids || !out_occluded || count <= 0) {
        return 0;
    }
    for (int32_t i = 0; i < count; i++) {
        out_occluded[i] = 0;
    }
    @autoreleasepool {
        NSArray<NSScreen *> *screens = [NSScreen screens];
        if (!screens || screens.count == 0) {
            return 0;
        }
        CGFloat primary_h = screens[0].frame.size.height;

        /* Convert each requested display's frame & visibleFrame into Quartz top-left coordinates. */
        CGRect full_rects[16];
        CGRect vis_rects[16];
        int32_t n = count < 16 ? count : 16;
        int valid_mask = 0;

        for (int32_t i = 0; i < n; i++) {
            full_rects[i] = CGRectZero;
            vis_rects[i] = CGRectZero;
            for (NSScreen *s in screens) {
                if (screen_display_id(s) == display_ids[i]) {
                    NSRect f = [s frame];
                    NSRect vf = [s visibleFrame];
                    full_rects[i] = CGRectMake(f.origin.x, primary_h - (f.origin.y + f.size.height), f.size.width, f.size.height);
                    vis_rects[i] = CGRectMake(vf.origin.x, primary_h - (vf.origin.y + vf.size.height), vf.size.width, vf.size.height);
                    valid_mask |= (1 << i);
                    break;
                }
            }
        }
        if (valid_mask == 0) {
            return 0;
        }

        pid_t my_pid = getpid();
        CFArrayRef win_list = CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID
        );
        if (!win_list) {
            return 0;
        }

        NSArray *windows = (__bridge_transfer NSArray *)win_list;
        for (NSDictionary *win in windows) {
            NSNumber *pidNum = win[(id)kCGWindowOwnerPID];
            if (pidNum && [pidNum intValue] == my_pid) {
                continue;
            }
            NSNumber *layerNum = win[(id)kCGWindowLayer];
            if (!layerNum || [layerNum intValue] != 0) {
                continue;
            }
            NSNumber *alphaNum = win[(id)kCGWindowAlpha];
            if (alphaNum && [alphaNum doubleValue] < 0.98) {
                continue;
            }
            NSString *owner = win[(id)kCGWindowOwnerName];
            if (owner && ([owner isEqualToString:@"Window Server"] ||
                          [owner isEqualToString:@"Dock"] ||
                          [owner isEqualToString:@"Wallpaper"] ||
                          [owner isEqualToString:@"Notification Center"] ||
                          [owner isEqualToString:@"Control Center"] ||
                          [owner isEqualToString:@"SystemUIServer"])) {
                continue;
            }

            NSDictionary *boundsDict = win[(id)kCGWindowBounds];
            CGRect wb = CGRectZero;
            if (!boundsDict || !CGRectMakeWithDictionaryRepresentation((__bridge CFDictionaryRef)boundsDict, &wb)) {
                continue;
            }
            if (wb.size.width < 200.0 || wb.size.height < 200.0) {
                continue;
            }

            for (int32_t i = 0; i < n; i++) {
                if (out_occluded[i] || !(valid_mask & (1 << i))) {
                    continue;
                }
                /* Check if window covers >= 97% of visible usable area (maximized app)
                 * OR >= 97% of full screen (native macOS Fullscreen Space / game). */
                CGRect interVis = CGRectIntersection(wb, vis_rects[i]);
                if (!CGRectIsNull(interVis) && vis_rects[i].size.width > 0 && vis_rects[i].size.height > 0) {
                    if (interVis.size.width >= vis_rects[i].size.width * 0.97 &&
                        interVis.size.height >= vis_rects[i].size.height * 0.97) {
                        out_occluded[i] = 1;
                        continue;
                    }
                }
                CGRect interFull = CGRectIntersection(wb, full_rects[i]);
                if (!CGRectIsNull(interFull) && full_rects[i].size.width > 0 && full_rects[i].size.height > 0) {
                    if (interFull.size.width >= full_rects[i].size.width * 0.97 &&
                        interFull.size.height >= full_rects[i].size.height * 0.97) {
                        out_occluded[i] = 1;
                    }
                }
            }
        }
        return 0;
    }
}

/* --------------------------------------------------------------------------
 * Wallpaper Desktop NSWindow + CoreAnimation Surface
 * -------------------------------------------------------------------------- */

typedef struct WpeMacWindow {
    void *window_ref;       /* CFBridgingRetain(NSWindow *) */
    void *player_layer_ref; /* Optional CFBridgingRetain(AVPlayerLayer *) */
    uint32_t display_id;
} WpeMacWindow;

static NSWindowLevel resolve_window_level(int32_t layer_mode) {
    switch (layer_mode) {
        case WPE_LAYER_BOTTOM:
            return (NSWindowLevel)(CGWindowLevelForKey(kCGNormalWindowLevelKey) - 1);
        case WPE_LAYER_TOP:
            return (NSWindowLevel)CGWindowLevelForKey(kCGFloatingWindowLevelKey);
        case WPE_LAYER_OVERLAY:
            return (NSWindowLevel)CGWindowLevelForKey(kCGScreenSaverWindowLevelKey);
        case WPE_LAYER_BACKGROUND:
        default:
            /* Strictly above static system wallpaper and strictly below Finder desktop icons. */
            return (NSWindowLevel)(CGWindowLevelForKey(kCGDesktopWindowLevelKey) + 1);
    }
}

static CALayerContentsGravity gravity_from_scaling(int32_t scaling_mode) {
    switch (scaling_mode) {
        case WPE_SCALE_FIT:
            return kCAGravityResizeAspect;
        case WPE_SCALE_STRETCH:
            return kCAGravityResize;
        case WPE_SCALE_FILL:
        case WPE_SCALE_DEFAULT:
        default:
            return kCAGravityResizeAspectFill;
    }
}

static AVLayerVideoGravity video_gravity_from_scaling(int32_t scaling_mode) {
    switch (scaling_mode) {
        case WPE_SCALE_FIT:
            return AVLayerVideoGravityResizeAspect;
        case WPE_SCALE_STRETCH:
            return AVLayerVideoGravityResize;
        case WPE_SCALE_FILL:
        case WPE_SCALE_DEFAULT:
        default:
            return AVLayerVideoGravityResizeAspectFill;
    }
}

static NSScreen *find_screen_by_id(uint32_t display_id) {
    for (NSScreen *s in [NSScreen screens]) {
        if (screen_display_id(s) == display_id) {
            return s;
        }
    }
    return nil;
}

WpeMacWindow *wpe_mac_window_create(uint32_t display_id, int32_t layer_mode) {
    @autoreleasepool {
        NSScreen *screen = find_screen_by_id(display_id);
        if (!screen) {
            return NULL;
        }
        NSRect frame = [screen frame];
        NSWindow *win = [[NSWindow alloc] initWithContentRect:frame
                                                    styleMask:NSWindowStyleMaskBorderless
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        if (!win) {
            return NULL;
        }

        [win setFrame:frame display:NO];
        [win setLevel:resolve_window_level(layer_mode)];
        [win setOpaque:YES];
        [win setHasShadow:NO];
        [win setIgnoresMouseEvents:YES];
        [win setCanHide:NO];
        [win setReleasedWhenClosed:NO];
        [win setBackgroundColor:[NSColor blackColor]];
        [win setCollectionBehavior:
            NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorStationary |
            NSWindowCollectionBehaviorIgnoresCycle |
            NSWindowCollectionBehaviorFullScreenAuxiliary];

        NSView *view = [win contentView];
        [view setWantsLayer:YES];
        CALayer *rootLayer = [view layer];
        if (!rootLayer) {
            rootLayer = [CALayer layer];
            [view setLayer:rootLayer];
        }
        rootLayer.opaque = YES;
        rootLayer.backgroundColor = CGColorGetConstantColor(kCGColorBlack);
        rootLayer.masksToBounds = YES;
        rootLayer.contentsGravity = kCAGravityResize;

        [win orderBack:nil];
        [win setIsVisible:YES];

        WpeMacWindow *handle = (WpeMacWindow *)calloc(1, sizeof(WpeMacWindow));
        if (!handle) {
            [win close];
            return NULL;
        }
        handle->window_ref = (void *)CFBridgingRetain(win);
        handle->display_id = display_id;
        return handle;
    }
}

int32_t wpe_mac_window_sync_frame(WpeMacWindow *handle) {
    if (!handle || !handle->window_ref) return -1;
    @autoreleasepool {
        NSScreen *screen = find_screen_by_id(handle->display_id);
        if (!screen) {
            return -1;
        }
        NSWindow *win = (__bridge NSWindow *)handle->window_ref;
        NSRect frame = [screen frame];
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        [win setFrame:frame display:YES];
        if (handle->player_layer_ref) {
            AVPlayerLayer *pl = (__bridge AVPlayerLayer *)handle->player_layer_ref;
            pl.frame = [win contentView].bounds;
        }
        [CATransaction commit];
        return 0;
    }
}

void wpe_mac_window_destroy(WpeMacWindow *handle) {
    if (!handle) return;
    @autoreleasepool {
        if (handle->player_layer_ref) {
            AVPlayerLayer *pl = (__bridge_transfer AVPlayerLayer *)handle->player_layer_ref;
            [pl removeFromSuperlayer];
            pl.player = nil;
            handle->player_layer_ref = NULL;
        }
        if (handle->window_ref) {
            NSWindow *win = (__bridge_transfer NSWindow *)handle->window_ref;
            [win orderOut:nil];
            [win close];
            handle->window_ref = NULL;
        }
        free(handle);
    }
}

/* --------------------------------------------------------------------------
 * Zero-Copy IOSurface Allocation & CALayer Presentation
 * -------------------------------------------------------------------------- */

void *wpe_mac_iosurface_create(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return NULL;
    @autoreleasepool {
        NSDictionary *props = @{
            (id)kIOSurfaceWidth: @(width),
            (id)kIOSurfaceHeight: @(height),
            (id)kIOSurfaceBytesPerElement: @4,
            (id)kIOSurfacePixelFormat: @(kCVPixelFormatType_32BGRA)
        };
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        return (void *)surf;
    }
}

void wpe_mac_iosurface_release(void *surf_ptr) {
    if (surf_ptr) {
        CFRelease((IOSurfaceRef)surf_ptr);
    }
}

void wpe_mac_window_present_iosurface(WpeMacWindow *handle, void *surf_ptr, int32_t scaling_mode) {
    if (!handle || !handle->window_ref || !surf_ptr) return;
    @autoreleasepool {
        NSWindow *win = (__bridge NSWindow *)handle->window_ref;
        CALayer *layer = [[win contentView] layer];
        if (!layer) return;

        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        layer.contentsGravity = gravity_from_scaling(scaling_mode);
        layer.contents = (__bridge id)(IOSurfaceRef)surf_ptr;
        [CATransaction commit];
    }
}

/* --------------------------------------------------------------------------
 * Zero-GL Hardware Video Fast Path (AVQueuePlayer + AVPlayerLooper + AVPlayerLayer)
 * -------------------------------------------------------------------------- */

typedef struct WpeMacVideoPlayer {
    void *player_ref;  /* CFBridgingRetain(AVQueuePlayer *) */
    void *looper_ref;  /* CFBridgingRetain(AVPlayerLooper *) */
    int32_t is_playing;
} WpeMacVideoPlayer;

WpeMacVideoPlayer *wpe_mac_video_player_create(const char *path,
                                               int32_t muted,
                                               float volume,
                                               char *err_buf,
                                               size_t err_cap) {
    if (!path || path[0] == '\0') {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "empty video path");
        return NULL;
    }
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:path];
        if (!nsPath) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "invalid UTF-8 video path");
            return NULL;
        }
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url
                                                options:@{ AVURLAssetPreferPreciseDurationAndTimingKey: @NO }];
        if (!asset || !asset.playable) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "AVFoundation cannot play `%s` natively", path);
            }
            return NULL;
        }
        NSArray<AVAssetTrack *> *vtracks = [asset tracksWithMediaType:AVMediaTypeVideo];
        if (vtracks.count == 0) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "no video track in media file");
            return NULL;
        }

        AVPlayerItem *item = [AVPlayerItem playerItemWithAsset:asset];
        AVQueuePlayer *player = [AVQueuePlayer queuePlayerWithItems:@[]];
        if (!player || !item) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "failed creating AVQueuePlayer");
            return NULL;
        }

        /* CRITICAL for MacBook battery: never prevent display sleep! */
        player.preventsDisplaySleepDuringVideoPlayback = NO;
        player.actionAtItemEnd = AVPlayerActionAtItemEndNone;
        player.automaticallyWaitsToMinimizeStalling = NO;
        player.muted = (muted != 0);
        player.volume = (volume < 0.0f) ? 0.0f : (volume > 1.0f ? 1.0f : volume);

        AVPlayerLooper *looper = [AVPlayerLooper playerLooperWithPlayer:player templateItem:item];
        if (!looper) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "failed creating AVPlayerLooper");
            return NULL;
        }

        WpeMacVideoPlayer *vp = (WpeMacVideoPlayer *)calloc(1, sizeof(WpeMacVideoPlayer));
        if (!vp) {
            [looper disableLooping];
            return NULL;
        }
        vp->player_ref = (void *)CFBridgingRetain(player);
        vp->looper_ref = (void *)CFBridgingRetain(looper);
        vp->is_playing = 0;
        return vp;
    }
}

int32_t wpe_mac_window_attach_video_player(WpeMacWindow *win_handle,
                                           WpeMacVideoPlayer *player_handle,
                                           int32_t scaling_mode) {
    if (!win_handle || !win_handle->window_ref || !player_handle || !player_handle->player_ref) {
        return -1;
    }
    @autoreleasepool {
        NSWindow *win = (__bridge NSWindow *)win_handle->window_ref;
        CALayer *rootLayer = [[win contentView] layer];
        if (!rootLayer) return -1;

        if (win_handle->player_layer_ref) {
            AVPlayerLayer *old = (__bridge_transfer AVPlayerLayer *)win_handle->player_layer_ref;
            [old removeFromSuperlayer];
            old.player = nil;
            win_handle->player_layer_ref = NULL;
        }

        AVQueuePlayer *player = (__bridge AVQueuePlayer *)player_handle->player_ref;
        AVPlayerLayer *pl = [AVPlayerLayer playerLayerWithPlayer:player];
        pl.frame = [win contentView].bounds;
        pl.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        pl.videoGravity = video_gravity_from_scaling(scaling_mode);
        pl.opaque = YES;
        pl.backgroundColor = CGColorGetConstantColor(kCGColorBlack);

        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        rootLayer.contents = nil;
        [rootLayer addSublayer:pl];
        [CATransaction commit];

        win_handle->player_layer_ref = (void *)CFBridgingRetain(pl);
        return 0;
    }
}

void wpe_mac_video_player_set_playing(WpeMacVideoPlayer *vp, int32_t playing) {
    if (!vp || !vp->player_ref) return;
    int32_t want = (playing != 0) ? 1 : 0;
    if (vp->is_playing == want) return;
    @autoreleasepool {
        AVQueuePlayer *player = (__bridge AVQueuePlayer *)vp->player_ref;
        if (want) {
            [player play];
        } else {
            [player pause];
        }
        vp->is_playing = want;
    }
}

void wpe_mac_video_player_set_audio(WpeMacVideoPlayer *vp, int32_t muted, float volume) {
    if (!vp || !vp->player_ref) return;
    @autoreleasepool {
        AVQueuePlayer *player = (__bridge AVQueuePlayer *)vp->player_ref;
        player.muted = (muted != 0);
        player.volume = (volume < 0.0f) ? 0.0f : (volume > 1.0f ? 1.0f : volume);
    }
}

void wpe_mac_video_player_destroy(WpeMacVideoPlayer *vp) {
    if (!vp) return;
    @autoreleasepool {
        if (vp->looper_ref) {
            AVPlayerLooper *looper = (__bridge_transfer AVPlayerLooper *)vp->looper_ref;
            [looper disableLooping];
            vp->looper_ref = NULL;
        }
        if (vp->player_ref) {
            AVQueuePlayer *player = (__bridge_transfer AVQueuePlayer *)vp->player_ref;
            [player pause];
            [player removeAllItems];
            vp->player_ref = NULL;
        }
        free(vp);
    }
}
