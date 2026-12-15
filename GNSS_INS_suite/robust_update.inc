// GNSS_INS_SUITE: new code; keep original EKF implementation intact.
// Mode 0: monitor only, 1: hard NIS gate, 2: bounded adaptive R.
{
    const char* mode_text = std::getenv("GINS_ROBUST_MODE");
    const int mode = mode_text ? std::atoi(mode_text) : 0;
    const Eigen::Vector3d innovation = dz - H_gnsspos * dx_;
    const Eigen::Matrix3d S = H_gnsspos * Cov_ * H_gnsspos.transpose() + R_gnsspos;
    Eigen::LDLT<Eigen::Matrix3d> solver(S);
    const bool valid = solver.info() == Eigen::Success &&
        solver.vectorD().allFinite() && (solver.vectorD().array() > 0).all() && innovation.allFinite();
    const double nis = valid ? innovation.dot(solver.solve(innovation)) : -1.0;
    const bool ok = valid && std::isfinite(nis) && nis >= 0.0;
    double factor = 1.0;
    int action = 0; // 0 normal, 1 downweight, 2 reject
    if (mode != 0 && !ok) action = 2;
    if (ok && mode == 1 && nis > 16.266236) action = 2;
    if (ok && mode == 2) {
        if (nis > 100.0) action = 2;
        else if (nis > 7.814728) {
            // Inflate measurement covariance (not standard deviation).
            factor = std::min(100.0, nis / 7.814728);
            action = 1;
        }
    }
    std::printf("\nGINS_NIS,%.9f,%.12g,%.12g,%d\n", gnssdata.time, ok ? nis : -1.0, factor, action);
    if (action != 2) {
        R_gnsspos *= factor;
        EKFUpdate(dz, H_gnsspos, R_gnsspos);
    }
}
