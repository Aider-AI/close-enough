// Two classes of Apple's XCTest that the public API does not declare. The public API can only drag in a straight
// line, and a swiped word needs a path through several keys. These classes send a touch along any path, with a time
// for each point. WebDriverAgent and Appium use them the same way. They are used only by this UI test target,
// which is not part of the app or the keyboard.

#import <UIKit/UIKit.h>

@interface XCPointerEventPath : NSObject
- (instancetype)initForTouchAtPoint:(CGPoint)point offset:(double)offset;
- (void)moveToPoint:(CGPoint)point atOffset:(double)offset;
- (void)liftUpAtOffset:(double)offset;
@end

@interface XCSynthesizedEventRecord : NSObject
- (instancetype)initWithName:(NSString *)name interfaceOrientation:(UIInterfaceOrientation)orientation;
- (void)addPointerEventPath:(XCPointerEventPath *)path;
- (BOOL)synthesizeWithError:(NSError **)error;
@end

@protocol XCUIEventSynthesizing <NSObject>
- (void)synthesizeEvent:(XCSynthesizedEventRecord *)event completion:(void (^)(BOOL result, NSError *error))completion;
@end

@interface XCUIDevice (Private)
- (id<XCUIEventSynthesizing>)eventSynthesizer;
@end
