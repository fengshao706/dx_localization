//
// Created by root on 2026/11/27.
//

#ifndef DX_LOCALIZATION_GRAPH_MANAGER_HPP
#define DX_LOCALIZATION_GRAPH_MANAGER_HPP

#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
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

    /**@brief 注册因子图变更回调，每次成功新增因子后触发
     * **/
    void setChangeCallback(std::function<void()> callback)
    {
      std::lock_guard<std::mutex> lock(callback_mutex_);
      change_callback_ = std::move(callback);
    }

    /**@brief 重置因子图
     * **/
    void reset()
    {
      std::lock_guard<std::mutex> lock(mutex_);
      graph_.resize(0);
      values_.clear();
      key_stamps_.clear();
    }

    /**@brief 添加先验锚点因子
     * **/
    bool addPriorFactor(const int index, const Eigen::Matrix4d& pose, const Eigen::Matrix<double, 6, 6> covariance, const double timestamp)
    {
      try
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const gtsam::Key key = gtsam::Symbol('x', static_cast<uint64_t>(index));
        if (values_.exists(key))
        {
          return false;
        }

        const gtsam::Pose3 prior(pose);
        const auto noise = gtsam::noiseModel::Gaussian::Covariance(toGtsamCovariance(covariance));

        graph_.add(gtsam::PriorFactor<gtsam::Pose3>(key, prior, noise));
        values_.insert(key, prior);
        key_stamps_[key] = timestamp;
      }
      catch (const std::exception&)
      {
        return false;
      }
      notifyChange();
      return true;
    }

    /**@brief 添加里程计因子（相邻关键帧之间的相对约束）
     * **/
    bool addOdometryFactor(const int from_index, const int to_index, const Eigen::Matrix4d& relative_pose,
                           const Eigen::Matrix<double, 6, 6> covariance, const double timestamp)
    {
      return addRelativeFactor(from_index, to_index, relative_pose, covariance, timestamp);
    }

    /**@brief 添加配准因子（GICP 得到的相对位姿约束）
     * **/
    bool addRegistrationFactor(const int from_index, const int to_index, const Eigen::Matrix4d& relative_pose,
                               const Eigen::Matrix<double, 6, 6> covariance, const double timestamp)
    {
      return addRelativeFactor(from_index, to_index, relative_pose, covariance, timestamp);
    }

    bool addRegistrationFactor(const int from_index, const int to_index,
                               const Eigen::Matrix4d& relative_in_from_frame,
                               const Eigen::Matrix4d& from_pose_of_relative,
                               const Eigen::Matrix<double, 6, 6> covariance, const double timestamp)
    {
      try
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const gtsam::Key from_key = gtsam::Symbol('x', static_cast<uint64_t>(from_index));
        const gtsam::Key to_key = gtsam::Symbol('x', static_cast<uint64_t>(to_index));
        if (from_key == to_key || !values_.exists(from_key) || !values_.exists(to_key))
        {
          return false;
        }

        const gtsam::Pose3 from_current = values_.at<gtsam::Pose3>(from_key);
        const gtsam::Pose3 from_snapshot(from_pose_of_relative);
        const gtsam::Pose3 relative =
          from_current * from_snapshot.inverse() * gtsam::Pose3(relative_in_from_frame);
        const auto noise = gtsam::noiseModel::Gaussian::Covariance(toGtsamCovariance(covariance));

        graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(from_key, to_key, relative, noise));
        key_stamps_.emplace(to_key, timestamp);
      }
      catch (const std::exception&)
      {
        return false;
      }
      notifyChange();
      return true;
    }

    /**@brief 添加运行时配准因子
     * **/
    bool addRegisFactor(const int index, const Eigen::Matrix4d& measurement,
                        const Eigen::MatrixXd& sqrt_information, const double timestamp)
    {
      try
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const gtsam::Key key = gtsam::Symbol('x', static_cast<uint64_t>(index));
        if (!values_.exists(key) || sqrt_information.rows() == 0 || sqrt_information.cols() != 6)
        {
          return false;
        }
        const gtsam::Pose3 pose(measurement);

        graph_.emplace_shared<ProjectedPoseFactor>(key, pose, sqrt_information);
        key_stamps_.emplace(key, timestamp);
      }
      catch (const std::exception&)
      {
        return false;
      }
      notifyChange();
      return true;
    }

    /**@brief 执行非线性最小二乘优化
     ***/
    bool optimize()
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (graph_.empty() || values_.size() == 0)
      {
        return false;
      }
      try
      {
        gtsam::LevenbergMarquardtOptimizer optimizer(graph_, values_);
        values_ = optimizer.optimize();
        return true;
      }
      catch (const std::exception&)
      {
        return false;
      }
    }

    /**@brief 根据index获取对应的优化后的位姿
     *@param index 因子图位姿下标
     * **/
    std::optional<Eigen::Matrix4d> getOptimizedPose(const int index) const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const gtsam::Key key = gtsam::Symbol('x', static_cast<uint64_t>(index));
      if (!values_.exists(key))
      {
        return std::nullopt;
      }
      return values_.at<gtsam::Pose3>(key).matrix();
    }

    /**@brief 获取一系列优化后的位姿
     *@param indices 因子图位姿下标数组
     * **/
    std::vector<std::pair<int, Eigen::Matrix4d>> getOptimizedPoses(const std::vector<int>& indices) const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      std::vector<std::pair<int, Eigen::Matrix4d>> result;
      result.reserve(indices.size());
      for (const int index : indices)
      {
        const gtsam::Key key = gtsam::Symbol('x', static_cast<std::uint64_t>(index));
        if (values_.exists(key))
        {
          result.emplace_back(index, values_.at<gtsam::Pose3>(key).matrix());
        }
      }
      return result;
    }

    /**@brief 获取因子图因子总数
     * **/
    std::size_t getFactorCount() const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return graph_.size();
    }

  private:
    bool addRelativeFactor(const int from_index, const int to_index, const Eigen::Matrix4d& relative_pose,
                           const Eigen::Matrix<double, 6, 6> covariance, const double timestamp)
    {
      try
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const gtsam::Key from_key = gtsam::Symbol('x', static_cast<uint64_t>(from_index));
        const gtsam::Key to_key = gtsam::Symbol('x', static_cast<uint64_t>(to_index));
        if (from_key == to_key)
        {
          return false;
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
      catch (const std::exception&)
      {
        return false;
      }
      notifyChange();
      return true;
    }

    /**@brief 成功修改因子图时调用，可触发由外部注册的回调
     * **/
    void notifyChange()
    {
      std::function<void()> callback;
      {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        callback = change_callback_;
      }
      if (callback)
      {
        callback();
      }
    }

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

    gtsam::NonlinearFactorGraph graph_;
    gtsam::Values values_;
    std::unordered_map<gtsam::Key, double> key_stamps_;
    mutable std::mutex mutex_;
    std::mutex callback_mutex_;
    std::function<void()> change_callback_;
  };
}

#endif //DX_LOCALIZATION_GRAPH_MANAGER_HPP
