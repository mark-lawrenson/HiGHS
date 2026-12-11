//! Port of `extern/metis/libmetis/options.c`: routines for dealing with
//! options and ctrl_t. Printing (PrintCtrl) is not ported: HiGHS runs METIS
//! with dbglvl 0.
use crate::ext::metis::libmetis::defs::OMETIS_DEFAULT_UFACTOR;
use crate::ext::metis::libmetis::macros::{GETOPTION, I2RUBFACTOR};
use crate::ext::metis::libmetis::struct_::{ctrl_t, graph_t};
use crate::ext::metis::metis::*;

/// This function creates and sets the run parameters (ctrl_t)
pub fn SetupCtrl(
    optype: idx_t,
    options: Option<&[idx_t]>,
    ncon: idx_t,
    nparts: idx_t,
    tpwgts: Option<&[real_t]>,
    ubvec: Option<&[real_t]>,
) -> Option<Box<ctrl_t>> {
    let mut ctrl = Box::new(ctrl_t {
        optype: 0,
        dbglvl: 0,
        ctype: 0,
        iptype: 0,
        rtype: 0,
        CoarsenTo: 0,
        no2hop: 0,
        nseps: 0,
        ufactor: 0,
        compress: 0,
        ccorder: 0,
        seed: 0,
        niter: 0,
        dropedges: 0,
        maxvwgt: Vec::new(),
        ncon: 0,
        nparts: 0,
        pfactor: 0.0,
        ubfactors: Vec::new(),
        tpwgts: Vec::new(),
        pijbm: Vec::new(),
        cfactor: 0.0,
        rng_state: 0,
        should_stop: None,
        stop_data: std::ptr::null_mut(),
        stopped: 0,
    });

    match optype {
        METIS_OP_OMETIS => {
            ctrl.rtype = GETOPTION(options, METIS_OPTION_RTYPE, METIS_RTYPE_SEP1SIDED);
            ctrl.iptype = GETOPTION(options, METIS_OPTION_IPTYPE, METIS_IPTYPE_EDGE);
            ctrl.nseps = GETOPTION(options, METIS_OPTION_NSEPS, 1);
            ctrl.niter = GETOPTION(options, METIS_OPTION_NITER, 10);
            ctrl.ufactor = GETOPTION(options, METIS_OPTION_UFACTOR, OMETIS_DEFAULT_UFACTOR);
            ctrl.compress = GETOPTION(options, METIS_OPTION_COMPRESS, 1);
            ctrl.ccorder = GETOPTION(options, METIS_OPTION_CCORDER, 0);
            ctrl.pfactor = (0.1 * GETOPTION(options, METIS_OPTION_PFACTOR, 0) as f64) as real_t;
            ctrl.CoarsenTo = 100;
        }
        _ => panic!("Unknown optype of {optype}"),
    }

    // common options
    ctrl.ctype = GETOPTION(options, METIS_OPTION_CTYPE, METIS_CTYPE_SHEM);
    ctrl.no2hop = GETOPTION(options, METIS_OPTION_NO2HOP, 0);
    ctrl.seed = GETOPTION(options, METIS_OPTION_SEED, -1);
    ctrl.dbglvl = GETOPTION(options, METIS_OPTION_DBGLVL, 0);
    ctrl.dropedges = GETOPTION(options, METIS_OPTION_DROPEDGES, 0);

    // set non-option information
    ctrl.optype = optype;
    ctrl.ncon = ncon;
    ctrl.nparts = nparts;
    ctrl.maxvwgt = vec![0; ncon as usize];
    ctrl.rng_state = if ctrl.seed == -1 { 4321 } else { ctrl.seed as u32 };

    // setup the ubfactors
    ctrl.ubfactors = vec![I2RUBFACTOR(ctrl.ufactor) as real_t; ctrl.ncon as usize];
    if let Some(ubvec) = ubvec {
        ctrl.ubfactors.copy_from_slice(&ubvec[..ctrl.ncon as usize]);
    }
    for i in 0..ctrl.ncon as usize {
        ctrl.ubfactors[i] = (ctrl.ubfactors[i] as f64 + 0.0000499) as real_t;
    }
    if let Some(tpwgts) = tpwgts {
        ctrl.tpwgts = tpwgts.to_vec();
    }

    // Allocate memory for balance multipliers.
    ctrl.pijbm = vec![0.0; (nparts * ncon) as usize];

    if CheckParams(&ctrl) == 0 { None } else { Some(ctrl) }
}

/// Computes the per-partition/constraint balance multipliers
pub fn Setup2WayBalMultipliers(ctrl: &mut ctrl_t, graph: &graph_t, tpwgts: &[real_t]) {
    let ncon = graph.ncon as usize;
    for i in 0..2 {
        for j in 0..ncon {
            ctrl.pijbm[i * ncon + j] = graph.invtvwgt[j] / tpwgts[i * ncon + j];
        }
    }
}

/// This function checks the validity of user-supplied parameters
pub fn CheckParams(ctrl: &ctrl_t) -> i32 {
    match ctrl.optype {
        METIS_OP_OMETIS => {
            if ctrl.ctype != METIS_CTYPE_RM && ctrl.ctype != METIS_CTYPE_SHEM {
                return 0;
            }
            if ctrl.iptype != METIS_IPTYPE_EDGE && ctrl.iptype != METIS_IPTYPE_NODE {
                return 0;
            }
            if ctrl.rtype != METIS_RTYPE_SEP1SIDED && ctrl.rtype != METIS_RTYPE_SEP2SIDED {
                return 0;
            }
            if ctrl.nseps <= 0 || ctrl.niter <= 0 || ctrl.ufactor <= 0 {
                return 0;
            }
            if ctrl.nparts != 3 || ctrl.ncon != 1 {
                return 0;
            }
            if ctrl.compress != 0 && ctrl.compress != 1 {
                return 0;
            }
            if ctrl.ccorder != 0 && ctrl.ccorder != 1 {
                return 0;
            }
            if ctrl.pfactor < 0.0 {
                return 0;
            }
            for i in 0..ctrl.ncon as usize {
                if ctrl.ubfactors[i] <= 1.0 {
                    return 0;
                }
            }
        }
        _ => return 0,
    }
    1
}
