//! Port of `highs/parallel/HighsSchedulerConstants.h`.

pub struct HighsSchedulerConstants;

impl HighsSchedulerConstants {
    pub const kNumTryFac: i32 = 16;
    pub const kMicroSecsBeforeSleep: i32 = 5000;
    pub const kMicroSecsBeforeGlobalSync: i32 = 1000;
    pub const kNumSpinTries: i32 = 10;
    pub const kTaskArraySize: usize = 8192;
    pub const kMaxTaskSize: usize = 64;
    pub const kCacheLineSize: usize = 64;
}
