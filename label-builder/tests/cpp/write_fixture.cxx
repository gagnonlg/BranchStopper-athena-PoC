// Writes a small branch dump with the real athena writer (BranchDumpEvent + BranchDumpWriter),
// so the Python reader is tested against the exact ROOT layout athena produces.
//   usage: write_fixture <out.root>
#include "src/detail/BranchDumpWriter.h"

#include <string>

using namespace ActsTrk::detail::BranchDump;

namespace {
  StateRecord state(int index, int parent, StopResult stop, int nMeas) {
    StateRecord s{};
    s.state_index = index;
    s.parent_index = parent;
    s.stop_result = static_cast<std::int8_t>(stop);
    s.stop_reason = static_cast<std::int8_t>(stop == StopResult::Continue ? StopReason::None : StopReason::Holes);
    s.n_meas = nMeas;
    s.ndf = 2 * nMeas;
    s.chi2 = 1.5f * nMeas;
    s.is_measurement = 1;
    s.is_sensitive = 1;
    s.meas_type = 1;
    s.measurement_index = 1000 + index;
    s.x = 30.f * (index + 1);
    s.pred_theta = s.filt_theta = 1.f;
    s.pred_phi = s.filt_phi = 0.1f;
    s.pred_qop = s.filt_qop = 0.001f;
    s.pred_cov_loc0 = s.pred_cov_loc1 = s.pred_cov_phi = s.pred_cov_theta = s.pred_cov_qop = 0.01f;
    s.filt_cov_loc0 = s.filt_cov_loc1 = s.filt_cov_phi = s.filt_cov_theta = s.filt_cov_qop = 0.01f;
    s.cut_min_meas = 7;
    s.cut_max_holes = 1;
    s.cut_max_outliers = 1;
    s.cut_max_holes_outliers = -1;
    s.cut_pt_min = -1.f;
    return s;
  }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string meta = R"({"schema_version": 1, "algorithm": "ActsTrackFindingAlg", "ambi_strategy": 2,
    "num_measurements_cut_off": [3], "branch_dump_seed_fraction": 1})";
  BranchDumpWriter writer(argv[1], meta);

  for (std::uint64_t eventNumber : {1001u, 1002u}) {
  BranchDumpEvent ev(42, eventNumber);
  // seed (0,0): fork. 0 -> 1 -> {2 natural selected, 3 drop, 4 -> 5 natural rejected}
  ev.beginSeed(0, 0, true);
  ev.addSeedMeasurement(11); ev.addSeedMeasurement(12); ev.addSeedMeasurement(13);
  ev.setSeedInit(0.f, 0.f, 0.1f, 1.f, 0.001f, 1.f, 0.5f);
  ev.recordState(state(0, -1, StopResult::Continue, 1));
  ev.recordState(state(1, 0, StopResult::Continue, 2));
  ev.recordState(state(2, 1, StopResult::Continue, 3));
  ev.recordState(state(3, 1, StopResult::Drop, 3));
  ev.recordState(state(4, 1, StopResult::Continue, 3));
  ev.recordState(state(5, 4, StopResult::Continue, 4));
  ev.recordFirstTrack(2);
  ev.recordFirstTrack(5);
  ev.recordCandidate(2, CandidateStatus::Accepted, 0);
  ev.recordCandidate(5, CandidateStatus::SelectionFail);
  ev.endSeed();
  // seed (0,1): duplicate, never ran CKF
  ev.beginSeed(0, 1, true);
  ev.setSeedStatus(SeedStatus::Duplicate);
  ev.endSeed();
  // seed (1,0): strip seed, chain ending Keep, accepted
  ev.beginSeed(1, 0, true);
  ev.recordState(state(0, -1, StopResult::Continue, 1));
  ev.recordState(state(1, 0, StopResult::Keep, 2));
  ev.recordFirstTrack(1);
  ev.recordCandidate(1, CandidateStatus::Accepted, 1);
  ev.endSeed();
  // seed (1,1): CKF error after two states
  ev.beginSeed(1, 1, true);
  ev.recordState(state(0, -1, StopResult::Continue, 1));
  ev.recordState(state(1, 0, StopResult::Continue, 2));
  ev.setSeedStatus(SeedStatus::CkfError);
  ev.endSeed();

  ev.resolveSelection(AmbiMode::DuringTF);
  writer.write(ev, 2);
  }
  writer.close();
  return 0;
}
