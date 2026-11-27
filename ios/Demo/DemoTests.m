// The README's demo: replays scripted touches into Messages, where the keyboard is open, so that the Simulator's
// screen recording shows the keyboard typing a message. scripts/demo.sh builds this target, records the screen and
// runs this test. scripts/demo_touches.py makes the touches.
//
// The touches are in key units (x in key widths, y in rows, as kb/layout.json). They become screen points by the
// keyboard's own geometry (KeyboardViewController.viewWillLayoutSubviews, KeysView.layoutSubviews), measured from
// the top of the keyboard on screen. The test finds the keyboard in Messages' element tree as the element of the
// keyboard's width and height. The environment gives these values (xcodebuild passes TEST_RUNNER_X as X):
//   DEMO_TOUCHES   the path of the touches file
//   DEMO_THREAD    the start of a thread's name in Messages' list: open that thread first
//   DEMO_DUMP=1    print Messages' element tree, and type nothing

#import <XCTest/XCTest.h>
#import "XCTPrivate.h"

@interface DemoTests : XCTestCase
@end

@implementation DemoTests

- (void)setUp {
    self.continueAfterFailure = NO;  // touches sent to the wrong place would type into Messages' other fields
}

- (void)testTypeDemo {
    NSDictionary *env = NSProcessInfo.processInfo.environment;
    XCUIApplication *messages = [[XCUIApplication alloc] initWithBundleIdentifier:@"com.apple.MobileSMS"];
    [messages activate];
    [NSThread sleepForTimeInterval:2.0];
    NSString *thread = env[@"DEMO_THREAD"];
    if (thread.length) {
        NSPredicate *named = [NSPredicate predicateWithFormat:@"label BEGINSWITH %@", thread];
        XCUIElement *row = [[messages.cells matchingPredicate:named] firstMatch];
        XCTAssertTrue([row waitForExistenceWithTimeout:10], @"Messages lists no thread %@", thread);
        [row tap];
        [NSThread sleepForTimeInterval:1.5];  // the thread slides in
    }
    if ([env[@"DEMO_DUMP"] isEqual:@"1"]) {
        NSLog(@"DEMO_TREE\n%@", messages.debugDescription);
        return;
    }
    XCUIElement *field = messages.textFields[@"messageBodyField"];
    XCTAssertTrue([field waitForExistenceWithTimeout:10], @"Messages shows no text field: open a new message first");
    if (!field.hasFocus) [field tap];
    [NSThread sleepForTimeInterval:1.0];  // the keyboard slides in

    NSData *data = [NSData dataWithContentsOfFile:env[@"DEMO_TOUCHES"]];
    XCTAssertNotNil(data, @"no touches file at DEMO_TOUCHES");
    NSDictionary *demo = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    NSDictionary *kb = demo[@"keyboard"];

    // The keyboard's geometry, as the keyboard computes it from the screen's width.
    double screenW = XCUIScreen.mainScreen.screenshot.image.size.width;
    double w = MIN(screenW, [kb[@"max_width"] doubleValue]);
    double unit = w / [kb[@"width"] doubleValue];
    double x0 = (screenW - w) / 2;
    double rows = [kb[@"rows"] doubleValue];
    double strip = [kb[@"strip"] doubleValue], bottom = [kb[@"bottom"] doubleValue];
    double height = round(strip + unit * [kb[@"row_aspect"] doubleValue] * rows + bottom);
    double rowH = (height - strip - bottom) / rows;
    // The keyboard is in another process, and a query for Messages' elements does not reach it. Messages' element
    // tree, as text, does show it: the element of the keyboard's width and height.
    double kbTop = -1;
    NSString *frame = [NSString stringWithFormat:@"\\{\\{0\\.0, ([0-9.]+)\\}, \\{%.1f, %.1f\\}\\}", screenW, height];
    NSRegularExpression *re = [NSRegularExpression regularExpressionWithPattern:frame options:0 error:nil];
    // On a wiped Simulator, iOS may open its own keyboard first, with a one-time card about swiping. Close the card,
    // then go to the next keyboard until ours is open.
    for (int i = 0; i < 12 && kbTop < 0; i++) {
        NSString *tree = messages.debugDescription;
        NSTextCheckingResult *m = [re firstMatchInString:tree options:0 range:NSMakeRange(0, tree.length)];
        if (m) {
            kbTop = [[tree substringWithRange:[m rangeAtIndex:1]] doubleValue];
        } else if (messages.buttons[@"Continue"].exists) {
            [messages.buttons[@"Continue"] tap];
        } else if (messages.buttons[@"Next keyboard"].exists) {
            [messages.buttons[@"Next keyboard"] tap];
        }
        if (kbTop < 0) [NSThread sleepForTimeInterval:1.0];
    }
    XCTAssertGreaterThan(kbTop, 0, @"no element of the keyboard's size (%.0f x %.0f pt): is the keyboard open?",
                         screenW, height);
    double keysTop = kbTop + strip;
    CGPoint (^point)(NSArray *) = ^CGPoint(NSArray *p) {
        return CGPointMake(x0 + [p[0] doubleValue] * unit, keysTop + [p[1] doubleValue] * rowH);
    };
    NSLog(@"DEMO_GEOMETRY screen %.1f, unit %.2f, row %.2f, keys from y %.1f", screenW, unit, rowH, keysTop);

    // One record per touch, sent one after another. A record plays all its paths at once, from their first point,
    // and a lift inside one path does not end the touch. The test runner takes one touch at a time, and each costs
    // it about 0.25 s more than the touch itself. So a touch goes at its planned time, or when the last one is done.
    XCSynthesizedEventRecord * (^record)(NSDictionary *) = ^XCSynthesizedEventRecord *(NSDictionary *t) {
        NSArray *pts = t[@"pts"];
        XCSynthesizedEventRecord *r = [[XCSynthesizedEventRecord alloc] initWithName:t[@"what"]
                                                               interfaceOrientation:UIInterfaceOrientationPortrait];
        XCPointerEventPath *path = [[XCPointerEventPath alloc] initForTouchAtPoint:point(pts[0]) offset:0];
        for (NSUInteger i = 1; i < pts.count; i++) {
            [path moveToPoint:point(pts[i]) atOffset:[pts[i][2] doubleValue]];
        }
        [path liftUpAtOffset:[pts.lastObject[2] doubleValue]];
        [r addPointerEventPath:path];
        return r;
    };
    // The tap on the empty box above opened iOS's edit menu ("AutoFill") over it. A key press closes the menu, so
    // a letter and delete go first, untimed, and leave the box empty again.
    for (NSDictionary *t in demo[@"clear"]) {
        NSError *err = nil;
        XCTAssertTrue([record(t) synthesizeWithError:&err], @"the key %@ was not pressed: %@", t[@"what"], err);
        [NSThread sleepForTimeInterval:0.5];
    }
    [NSThread sleepForTimeInterval:1.0];
    NSMutableArray<XCSynthesizedEventRecord *> *records = [NSMutableArray array];
    NSMutableArray<NSNumber *> *starts = [NSMutableArray array];
    for (NSDictionary *t in demo[@"touches"]) {
        [records addObject:record(t)];
        [starts addObject:t[@"start"]];
    }
    double lead = 0.5;  // seconds before the first touch
    double t0 = NSDate.date.timeIntervalSince1970 + lead;
    double late = 0;  // the most that a touch went after its planned time
    NSLog(@"DEMO_REPLAY_START %.3f", t0);
    for (NSUInteger k = 0; k < records.count; k++) {
        double wait = t0 + starts[k].doubleValue - NSDate.date.timeIntervalSince1970;
        if (wait > 0) [NSThread sleepForTimeInterval:wait];
        late = MAX(late, -wait);
        NSError *err = nil;
        double sent = NSDate.date.timeIntervalSince1970;
        XCTAssertTrue([records[k] synthesizeWithError:&err], @"touch %lu was not sent: %@", k, err);
        NSLog(@"DEMO_TOUCH %lu %@ at %.3f s, %.3f s long, took %.3f s", k, demo[@"touches"][k][@"what"], sent - t0,
              [[demo[@"touches"][k][@"pts"] lastObject][2] doubleValue], NSDate.date.timeIntervalSince1970 - sent);
    }
    NSLog(@"DEMO_REPLAY_END %.3f", NSDate.date.timeIntervalSince1970);
    NSLog(@"DEMO_LATE %.3f s at most", late);

    [NSThread sleepForTimeInterval:2.0];  // the last decode settles
    NSLog(@"DEMO_RESULT %@", field.value);
    // The top of the message box at its tallest: scripts/demo.sh keeps only the screen from a little above it down.
    NSLog(@"DEMO_BOX_TOP %.1f", field.frame.origin.y);
}

@end
