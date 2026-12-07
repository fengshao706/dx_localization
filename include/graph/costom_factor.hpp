//
// Created by root on 2026/11/28.
//

#ifndef DX_LOCALIZATION_COSTOM_FACTOR_HPP
#define DX_LOCALIZATION_COSTOM_FACTOR_HPP
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

class ProjectedPoseFactor : public gtsam::NoiseModelFactor1<gtsam::Pose3> {
public:
  using gtsam::NoiseModelFactor1<gtsam::Pose3>::evaluateError;

  /// 构造按有效平方根信息投影的绝对位姿因子。
  ProjectedPoseFactor(const gtsam::Key key, const gtsam::Pose3& measurement,
                           const Eigen::MatrixXd& sqrt_information)
      : gtsam::NoiseModelFactor1<gtsam::Pose3>(
            // 残差已经被 sqrt_information_ 投影成 r 维，因此 Unit 噪声也必须是 r 维。
            gtsam::noiseModel::Unit::Create(static_cast<std::size_t>(sqrt_information.rows())),
            key),
        measurement_(measurement),
        sqrt_information_(sqrt_information) {}

  /// 计算测量残差，并在请求时写出各状态的解析 Jacobian。
  gtsam::Vector evaluateError(const gtsam::Pose3& pose,
                              gtsam::Matrix* jacobian = nullptr) const override {
    if (jacobian) {
      gtsam::Matrix66 H_local;
      // local 是 measurement 与 pose 在 6 维切空间中的局部差；
      // H_local 是这个局部差对 pose 局部增量的雅可比。
      const gtsam::Vector6 local = measurement_.localCoordinates(pose, {}, H_local);
      // 右乘 sqrt_information_：把 6 维残差投影到 r 个可观方向。
      // 结果维度为 r x 6，对应噪声模型的 r 维残差。
      *jacobian = sqrt_information_ * H_local;
      return sqrt_information_ * local;
    }
    // 不需要雅可比时只计算投影残差，省掉 H_local 的求导开销。
    return sqrt_information_ * measurement_.localCoordinates(pose);
  }

private:
  /// 地图系下的绝对位姿测量。
  gtsam::Pose3 measurement_;
  /// r x 6 平方根信息；行数 r 即本次观测的数值秩。
  Eigen::MatrixXd sqrt_information_;
};

#endif //DX_LOCALIZATION_COSTOM_FACTOR_HPP
