//! Port of `highs/ipm/hipo/ipm/IpmData.cpp`, `highs/ipm/hipo/ipm/IpmData.h`.
use super::super::auxiliary::int_config::Int;
#[derive(Default)]
pub struct IpmIterData {
    pub sigma_aff: f64,
    pub sigma: f64,
    pub correctors: Int,
    pub num_solves: Int,
    pub min_theta: f64,
    pub max_theta: f64,
    pub min_prod: f64,
    pub max_prod: f64,
    pub num_small_prod: Int,
    pub num_large_prod: Int,
    pub omega: f64,
    pub factorisation_used: Int,
}
#[derive(Default)]
pub struct IpmData {
    pub record: Vec<IpmIterData>,
}
impl IpmData {
    pub fn append(&mut self) {
        self.record.push(IpmIterData::default());
    }
    pub fn back(&mut self) -> &mut IpmIterData {
        self.record.last_mut().unwrap()
    }
}
