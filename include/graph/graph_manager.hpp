//
// Created by root on 2026/11/27.
//

#ifndef DX_LOCALIZATION_GRAPH_MANAGER_HPP
#define DX_LOCALIZATION_GRAPH_MANAGER_HPP

#include <cstdint>
#include <unordered_map>

#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/geometry/Pose3.h>
#include "costom_factor.hpp"

namespace dx_localization
{
  class GraphManager
  {
  public:
    GraphManager() = default;

    void addPriorFactor(const int index, const Eigen::Matrix4d& pose, const Eigen::Matrix<double, 6, 6> covariance, const double timestamp)
    {
      const gtsam::Key key = gtsam::Symbol('x', static_cast<uint64_t>(index));
      if (values_.exists(key))
      {
        return;
      }

      const gtsam::Pose3 prior(pose);
      const auto noise = gtsam::noiseModel::Gaussian::Covariance(toGtsamCovariance(covariance));

      graph_.add(gtsam::PriorFactor<gtsam::Pose3>(key, prior, noise));
      values_.insert(key, prior);
      key_stamps_[key] = timestamp;
    }

    void addOdometryFactor(const int from_index, const int to_index, const Eigen::Matrix4d& relative_pose,
                           const Eigen::Matrix<double, 6, 6> covariance, const double timestamp)
    {
      const gtsam::Key from_key = gtsam::Symbol('x', static_cast<uint64_t>(from_index));
      const gtsam::Key to_key = gtsam::Symbol('x', static_cast<uint64_t>(to_index));
      if (from_key == to_key)
      {
        return;
      }

      const gtsam::Pose3 relative(relative_pose);
      const auto noise = gtsam::noiseModel::Gaussian::Covariance(toGtsamCovariance(covariance));

      graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(from_key, to_key, relative, noise));

      if (!values_.exists(to_key) && values_.exists(from_key))
      {
        values_.insert(to_key, values_.at<gtsam::Pose3>(from_key) * relative);
        key_stamps_[to_key] = timestamp;
      }
    }

    void addRegisFactor(const int index, const Eigen::Matrix4d& measurement,
                        const Eigen::MatrixXd& sqrt_information, const double timestamp)
    {
      const gtsam::Key key = gtsam::Symbol('x', static_cast<uint64_t>(index));
      const gtsam::Pose3 pose(measurement);

      graph_.emplace_shared<ProjectedPoseFactor>(key, pose, sqrt_information);

      if (!values_.exists(key))
      {
        values_.insert(key, pose);
        key_stamps_[key] = timestamp;
      }
    }

  private:
    static Eigen::Matrix<double, 6, 6> toGtsamCovariance(const Eigen::Matrix<double, 6, 6>& covariance)
    {
      constexpr int order[6] = {3, 4, 5, 0, 1, 2};
      Eigen::Matrix<double, 6, 6> converted;
      for (int i = 0; i < 6; ++i)
      {
        for (int j = 0; j < 6; ++j)
        {
          converted(i, j) = covariance(order[i], order[j]);
        }
      }
      return converted;
    }

    inline static gtsam::NonlinearFactorGraph graph_;
    inline static gtsam::Values values_;
    inline static std::unordered_map<gtsam::Key, double> key_stamps_;
  };
}

#endif //DX_LOCALIZATION_GRAPH_MANAGER_HPP
