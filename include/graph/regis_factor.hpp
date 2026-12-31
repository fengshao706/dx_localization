//
// Created by root on 2026/11/27.
//

#ifndef DX_LOCALIZATION_REGIS_FACTOR_HPP
#define DX_LOCALIZATION_REGIS_FACTOR_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <ros/ros.h>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <pcl/common/transforms.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <small_gicp/registration/registration_helper.hpp>
#include <Scancontext/Scancontext.h>
#include <LidarIris.h>

#include "common/config_server.hpp"
#include "common/logging.hpp"
#include "common/tools.hpp"
#include "common/types.hpp"

namespace dx_localization
{
  class RegisFactor
  {
  public:
    RegisFactor(std::vector<PriorMapFrame>& prior_map_frames, ConfigServer& config_server,
                const tf2_ros::Buffer& tf_buffer)
      : prior_map_frames_(prior_map_frames),
        config_server_(config_server),
        tf_buffer_(tf_buffer),
        iris_(std::max(1, config_server.get<int>("iris/nscale", 4)),
              std::max(1, config_server.get<int>("iris/minWaveLength", 18)),
              static_cast<float>(config_server.get<double>("iris/mult", 1.6)),
              static_cast<float>(config_server.get<double>("iris/sigmaOnf", 0.75)),
              std::max(1, config_server.get<int>("iris/matchNum", 50)))
    {
      ros::NodeHandle nh;
      regis_source_pub_ = nh.advertise<sensor_msgs::PointCloud2>("/localization/regis_source", 1);
      regis_target_pub_ = nh.advertise<sensor_msgs::PointCloud2>("/localization/regis_target", 1);
    }

    bool initialize()
    {
      if (!config_server_.get<bool>("gicp/enable", true))
      {
        return false;
      }

      setting_.type = small_gicp::RegistrationSetting::GICP;
      setting_.downsampling_resolution = config_server_.get<double>("gicp/downsampling_resolution", setting_.downsampling_resolution);
      setting_.max_correspondence_distance = config_server_.get<double>("gicp/max_correspondence_distance", setting_.max_correspondence_distance);
      setting_.max_iterations = config_server_.get<int>("gicp/max_iterations", setting_.max_iterations);
      setting_.num_threads = config_server_.get<int>("gicp/num_threads", setting_.num_threads);
      setting_.rotation_eps = config_server_.get<double>("gicp/rotation_eps", setting_.rotation_eps);
      setting_.translation_eps = config_server_.get<double>("gicp/translation_eps", setting_.translation_eps);
      setting_.verbose = config_server_.get<bool>("gicp/verbose", setting_.verbose);

      const std::string descriptor_type = config_server_.get<std::string>("scan_context/descriptor_type", "sc");
      use_iris_ = descriptor_type == "iris";
      if (use_iris_)
      {
        iris_loaded_ = loadIrisDatabase();
        if (!iris_loaded_)
        {
          DX_LOG_ERROR("relocalization", "iris descriptor database unavailable");
        }
      }

      initialized_ = true;
      return true;
    }

    /**@brief 用 Scan Context 在先验关键帧描述子里检索候选
     *@param cloud 当前帧点云
     *@return 按SC距离升序的候选数组
     * **/
    std::vector<ScanContextCandidate> searchCandidates(const pcl::PointCloud<pcl::PointXYZI>& cloud,
                                                       const ros::Time& stamp = ros::Time(0),const bool is_initialize = true,
                                                       const std::optional<Eigen::Matrix4d>& trusted_pose = std::nullopt) const
    {
      std::vector<ScanContextCandidate> result;
      if (cloud.empty() || prior_map_frames_.empty())
      {
        DX_LOG_ERROR("relocalization", "descriptor search skipped cloud_empty={} prior_frames={}",
                     cloud.empty(), prior_map_frames_.size());
        return result;
      }
      const bool use_iris = use_iris_;
      if (use_iris && !iris_loaded_)
      {
        DX_LOG_ERROR("relocalization", "iris descriptor database is not loaded");
        return result;
      }

      const int top_k = use_iris
                          ? std::max(1, config_server_.get<int>("iris/top_k", 5))
                          : std::max(1, config_server_.get<int>("scan_context/top_k", 5));
      const double threshold = use_iris
                                 ? config_server_.get<double>("iris/dist_threshold", 0.3)
                                 : config_server_.get<double>("scan_context/dist_threshold", 0.5);
      const double yaw_sign = use_iris
                                ? config_server_.get<double>("iris/yaw_sign", -1.0)
                                : config_server_.get<double>("scan_context/yaw_sign", -1.0);

      pcl::PointCloud<pcl::PointXYZI>::Ptr leveled = alignRollPitchToWorld(cloud, config_server_, tf_buffer_, stamp);
      if (!leveled)
      {
        DX_LOG_WARN("relocalization", "descriptor search leveling at stamp {:.6f} failed; retry with latest TF",
                    stamp.toSec());
        leveled = alignRollPitchToWorld(cloud, config_server_, tf_buffer_, ros::Time(0));
      }
      if (!leveled)
      {
        DX_LOG_WARN("relocalization", "descriptor search leveling failed; fallback to raw body cloud");
      }
      pcl::PointCloud<SCPointType> scan = leveled ? *leveled : cloud;

      SCManager sc_manager;
      Eigen::MatrixXd current_descriptor;
      LidarIris::FeatureDesc current_iris_feature;
      if (use_iris)
      {
        const cv::Mat1b iris_map = makeIrisMap(scan, iris_elev_min_deg_, iris_elev_max_deg_);
        current_iris_feature = iris_.GetFeature(iris_map);
        DX_LOG_DEBUG("relocalization", "iris search prior_frames={} descriptor={}x{} top_k={} threshold={} yaw_sign={}",
                     prior_map_frames_.size(), current_iris_feature.img.rows, current_iris_feature.img.cols,
                     top_k, threshold, yaw_sign);
        DX_LOG_DEBUG("relocalization", "iris query elev=({:.2f},{:.2f}) T={}x{} M={}x{}",
                     iris_elev_min_deg_, iris_elev_max_deg_,
                     current_iris_feature.T.rows, current_iris_feature.T.cols,
                     current_iris_feature.M.rows, current_iris_feature.M.cols);
      }
      else
      {
        current_descriptor = sc_manager.makeScancontext(scan);
        DX_LOG_DEBUG("relocalization", "scan context search prior_frames={} descriptor={}x{} top_k={} threshold={} yaw_sign={}",
                     prior_map_frames_.size(), current_descriptor.rows(), current_descriptor.cols(),
                     top_k, threshold, yaw_sign);
        DX_LOG_DEBUG("relocalization", "scan context query min={:.4f} max={:.4f} mean={:.4f} nonzero={}",
                     current_descriptor.minCoeff(), current_descriptor.maxCoeff(), current_descriptor.mean(),
                     (current_descriptor.array() != 0.0).count());
      }

      std::vector<std::size_t> all_indices(prior_map_frames_.size()); //所有先验帧的下标表示
      for (std::size_t i = 0; i < all_indices.size(); ++i)
      {
        all_indices[i] = i;
      }

      const auto has_descriptor = [&](const std::size_t i)
      {
        if (use_iris)
        {
          return i < iris_feature_valid_.size() && iris_feature_valid_[i];
        }
        return i < prior_map_frames_.size() && prior_map_frames_[i].descriptor.size() != 0;
      };

      const bool local_search = !is_initialize && trusted_pose.has_value();
      std::vector<std::size_t> search_indices;
      if (local_search)
      {
        const int local_k = std::max(1, config_server_.get<int>("scan_context/local_search_k", 10));
        const Eigen::Vector3d anchor = trusted_pose->block<3, 1>(0, 3);
        std::vector<std::pair<double, std::size_t>> ranked;
        ranked.reserve(prior_map_frames_.size());
        for (std::size_t i = 0; i < prior_map_frames_.size(); ++i)
        {
          const PriorMapFrame& frame = prior_map_frames_[i];
          if (!has_descriptor(i) || frame.local_map.empty())
          {
            continue;
          }
          const Eigen::Vector3d diff = frame.pose.translation() - anchor;
          ranked.emplace_back(diff.head<2>().squaredNorm(), i);
        }
        const std::size_t take = std::min(static_cast<std::size_t>(local_k), ranked.size());
        if (take > 0)
        {
          std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(take), ranked.end());
          search_indices.reserve(take);
          for (std::size_t j = 0; j < take; ++j)
          {
            search_indices.push_back(ranked[j].second);
          }
        }
        DX_LOG_INFO("relocalization",
                    "local {} search anchor=({:.3f},{:.3f}) k={} selected={}",
                    use_iris ? "iris" : "scan context", anchor.x(), anchor.y(), local_k, search_indices.size());
      }
      else if (!is_initialize)
      {
        DX_LOG_WARN("relocalization", "local {} search requested without trusted pose; fallback to global search",
                    use_iris ? "iris" : "scan context");
      }

      std::size_t evaluated = 0;
      std::size_t nonfinite = 0;
      std::size_t empty_prior = 0;
      double best_distance = std::numeric_limits<double>::infinity();
      int best_index = -1;
      const auto evaluate = [&](const std::vector<std::size_t>& indices)
      {
        result.clear();
        evaluated = 0;
        nonfinite = 0;
        empty_prior = 0;
        best_distance = std::numeric_limits<double>::infinity();
        best_index = -1;
        for (const std::size_t i : indices)
        {
          if (i >= prior_map_frames_.size() || !has_descriptor(i))
          {
            ++empty_prior;
            continue;
          }
          double distance = 0.0;
          double candidate_yaw = 0.0;
          if (use_iris)
          {
            int bias = 0;
            distance = static_cast<double>(iris_.Compare(current_iris_feature, iris_features_[i], &bias));
            candidate_yaw = yaw_sign * static_cast<double>(bias) * M_PI / 180.0;
          }
          else
          {
            Eigen::MatrixXd prior_descriptor = prior_map_frames_[i].descriptor;
            const std::pair<double, int> distance_yaw = sc_manager.distanceBtnScanContext(current_descriptor, prior_descriptor);
            distance = distance_yaw.first;
            candidate_yaw = yaw_sign * static_cast<double>(distance_yaw.second) * sc_manager.PC_UNIT_SECTORANGLE * M_PI / 180.0;
          }
          ++evaluated;
          if (!std::isfinite(distance))
          {
            ++nonfinite;
            continue;
          }
          if (distance < best_distance)
          {
            best_distance = distance;
            best_index = static_cast<int>(i);
          }
          if (distance > threshold)
          {
            continue;
          }

          ScanContextCandidate candidate;
          candidate.index = static_cast<int>(i);
          candidate.distance = distance;
          candidate.yaw = candidate_yaw;
          result.push_back(candidate);
        }

        std::sort(result.begin(), result.end(), [](const ScanContextCandidate& a, const ScanContextCandidate& b) {
          return a.distance < b.distance;
        });
        if (result.size() > static_cast<std::size_t>(top_k))
        {
          result.resize(static_cast<std::size_t>(top_k));
        }
      };

      if (local_search && !search_indices.empty())
      {
        evaluate(search_indices);
        if (result.empty())
        {
          DX_LOG_WARN("relocalization", "local {} search found no candidates; fallback to global search",
                      use_iris ? "iris" : "scan context");
          evaluate(all_indices);
        }
      }
      else
      {
        evaluate(all_indices);
      }
      DX_LOG_INFO("relocalization",
                   "{} candidates={} best_distance={:.4f} best_index={} evaluated={} nonfinite={} empty_prior={} threshold={}",
                   use_iris ? "iris" : "scan context",
                   result.size(), best_distance, best_index, evaluated, nonfinite, empty_prior, threshold);
      for (std::size_t i = 0; i < result.size() && i < 3; ++i)
      {
        DX_LOG_INFO("relocalization", "candidate[{}] index={} distance={:.4f} yaw={:.4f}",
                     i, result[i].index, result[i].distance, result[i].yaw);
      }
      return result;
    }

    /**@brief 初始化和恢复时的重定位配准
     *@param frontend_frames 前端帧数组对象
     *@param candidates 由SC检索出来的候选先验帧（含 yaw）
     *@param tf_buffer tf_buffer引用对象
     *@param anchor_pose 输出的锚点位姿
     *@param anchor_covariance 输出的锚点协方差
     *@param anchor_index 最终选中的先验帧下标
     *@return 配准成功时为true
     * **/
    bool regisPrior(const std::vector<FrontendFrame>& frontend_frames,
                    const std::vector<ScanContextCandidate>& candidates,
                    const tf2_ros::Buffer& tf_buffer,
                    Eigen::Matrix4d& anchor_pose,
                    Eigen::Matrix<double, 6, 6>& anchor_covariance,
                    int& anchor_index)
    {
      anchor_pose = Eigen::Matrix4d::Identity();
      anchor_covariance.setZero();
      anchor_index = -1;

      if (!initialized_)
      {
        ROS_WARN("RegisFactor not initialized");
        return false;
      }

      const int frame_num = std::max(1, config_server_.get<int>("gicp/frame_num", 5));
      if (static_cast<int>(frontend_frames.size()) < frame_num)
      {
        ROS_WARN("Not enough frontend frames: %zu < %d", frontend_frames.size(), frame_num);
        return false;
      }
      if (candidates.empty())
      {
        ROS_WARN("No scan context candidates for anchor registration");
        return false;
      }

      const int num_neighbors = config_server_.get<int>("gicp/num_neighbors", 20);
      const double min_inlier_ratio = config_server_.get<double>("gicp/min_inlier_ratio", 0.5);
      const double rmse_tolerance = config_server_.get<double>("gicp/rmse_tolerance", 1.0e-3);
      const double eigenvalue_tolerance = config_server_.get<double>("gicp/eigenvalue_tolerance", 0.05);
      const double condition_tolerance = config_server_.get<double>("gicp/condition_tolerance", 0.1);

      const std::size_t begin = frontend_frames.size() - static_cast<std::size_t>(frame_num);
      const FrontendFrame& reference = frontend_frames.back();

      Eigen::Isometry3d reference_pose; //参考帧位姿
      if (!poseToIsometry(reference.odometry.pose.pose, reference_pose))
      {
        ROS_WARN("Invalid reference pose");
        return false;
      }

      pcl::PointCloud<pcl::PointXYZI>::Ptr merged(new pcl::PointCloud<pcl::PointXYZI>());
      for (std::size_t i = begin; i < frontend_frames.size(); ++i)
      {
        const FrontendFrame& frame = frontend_frames[i];
        if (!frame.cloud_ptr || frame.cloud_ptr->empty())
        {
          ROS_WARN("Frontend frame %zu has empty cloud", i);
          return false;
        }

        Eigen::Isometry3d pose; //前端里程计位姿
        if (!poseToIsometry(frame.odometry.pose.pose, pose))
        {
          ROS_WARN("Frontend frame %zu has invalid pose", i);
          return false;
        }

        const Eigen::Isometry3d relative = reference_pose.inverse() * pose;
        pcl::PointCloud<pcl::PointXYZI> transformed;
        pcl::transformPointCloud(*frame.cloud_ptr, transformed, relative.matrix().cast<float>());
        *merged += transformed;
      }

      if (merged->empty())
      {
        ROS_WARN("Merged frontend cloud is empty");
        return false;
      }

      Eigen::Matrix4d level2body = Eigen::Matrix4d::Identity();
      pcl::PointCloud<pcl::PointXYZI>::Ptr leveled_source =
        alignRollPitchToWorld(*merged, config_server_, tf_buffer_, reference.timestamp, true, &level2body);
      if (!leveled_source)
      {
        DX_LOG_WARN("relocalization", "level TF at reference stamp {:.6f} unavailable; retry with latest TF",
                    reference.timestamp.toSec());
        leveled_source = alignRollPitchToWorld(*merged, config_server_, tf_buffer_, ros::Time(0), true, &level2body);
      }
      if (!leveled_source)
      {
        DX_LOG_ERROR("relocalization", "failed to level source cloud for anchor registration");
        return false;
      }
      merged = leveled_source;

      {
        const Eigen::Matrix3d R_level = level2body.block<3, 3>(0, 0);
        const double roll = std::atan2(R_level(2, 1), R_level(2, 2));
        const double pitch = std::asin(std::clamp(-R_level(2, 0), -1.0, 1.0));
        const double yaw = std::atan2(R_level(1, 0), R_level(0, 0));
        DX_LOG_INFO("relocalization", "anchor level transform rpy(deg)=({:.2f},{:.2f},{:.2f}) stamp={:.6f}",
                    roll * 180.0 / M_PI, pitch * 180.0 / M_PI, yaw * 180.0 / M_PI, reference.timestamp.toSec());
      }

      if (merged->size() <= static_cast<std::size_t>(num_neighbors))
      {
        ROS_WARN("Too few points after crop: %zu", merged->size());
        return false;
      }

      std::pair<small_gicp::PointCloud::Ptr, std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>>> source_preprocessed;
      try
      {
        source_preprocessed = small_gicp::preprocess_points(toPointVector(*merged), setting_.downsampling_resolution,
                                                            num_neighbors, setting_.num_threads);
      }
      catch (const std::exception& ex)
      {
        ROS_WARN("Source preprocessing failed: %s", ex.what());
        return false;
      }
      if (!source_preprocessed.first || source_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors))
      {
        ROS_WARN("Source cloud too small after downsampling");
        return false;
      }

      std::pair<small_gicp::PointCloud::Ptr,
                std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>>> target_preprocessed;
      bool found = false;
      AnchorQuality best_quality;
      for (const ScanContextCandidate& candidate : candidates)
      {
        const int index = candidate.index;
        if (index < 0 || index >= static_cast<int>(prior_map_frames_.size()))
        {
          ROS_WARN("Invalid candidate index %d", index);
          continue;
        }
        const PriorMapFrame& prior = prior_map_frames_[index];
        if (prior.local_map.empty())
        {
          continue;
        }

        small_gicp::RegistrationResult result;
        Eigen::Isometry3d init = Eigen::Isometry3d::Identity();
        try
        {
          target_preprocessed = small_gicp::preprocess_points(toPointVector(prior.local_map), setting_.downsampling_resolution,
                                                              num_neighbors, setting_.num_threads);
          if (!target_preprocessed.first || target_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors))
          {
            continue;
          }
          if (std::isfinite(candidate.yaw))
          {
            init.linear() = Eigen::AngleAxisd(candidate.yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
          }
          result = small_gicp::align(*target_preprocessed.first, *source_preprocessed.first, *target_preprocessed.second,
                                     init, setting_);
        }
        catch (const std::exception& ex)
        {
          ROS_WARN("GICP failed for candidate %d: %s", index, ex.what());
          continue;
        }

        if (regis_source_pub_ && regis_source_pub_.getNumSubscribers() > 0)
        {
          sensor_msgs::PointCloud2 message;
          pcl::toROSMsg(*merged, message);
          message.header.stamp = ros::Time::now();
          message.header.frame_id = config_server_.get<std::string>("ros/cloud_frame", "body");
          regis_source_pub_.publish(message);
        }
        if (regis_target_pub_ && regis_target_pub_.getNumSubscribers() > 0)
        {
          const Eigen::Matrix4f body_from_target =
            init.inverse().matrix().cast<float>();
          pcl::PointCloud<pcl::PointXYZI>::Ptr target_in_body(new pcl::PointCloud<pcl::PointXYZI>());
          pcl::transformPointCloud(prior.local_map, *target_in_body, body_from_target);
          sensor_msgs::PointCloud2 message;
          pcl::toROSMsg(*target_in_body, message);
          message.header.stamp = ros::Time::now();
          message.header.frame_id = config_server_.get<std::string>("ros/cloud_frame", "body");
          regis_target_pub_.publish(message);
        }

        if (!result.converged)
        {
          DX_LOG_ERROR("relocalization","gicp not converged");
          continue;
        }

        Eigen::Matrix<double, 6, 6> covariance;
        double min_eigenvalue = 0.0;
        double condition = 0.0;
        if (!validateAnchorObservability(result, covariance, min_eigenvalue, condition))
        {
          continue;
        }

        AnchorQuality quality;
        quality.rmse = calculateGeometricRmse(result, *source_preprocessed.first, *target_preprocessed.second);
        if (!std::isfinite(quality.rmse))
        {
          continue;
        }
        quality.min_eigenvalue = min_eigenvalue;
        quality.condition = condition;
        quality.inlier_ratio = static_cast<double>(result.num_inliers) / static_cast<double>(source_preprocessed.first->size());

        const bool selected = shouldReplaceAnchor(quality, best_quality, found, min_inlier_ratio, rmse_tolerance,
                                                  eigenvalue_tolerance, condition_tolerance);
        if (selected)
        {
          found = true;
          best_quality = quality;
          anchor_index = index;

          const Eigen::Matrix4d anchor_leveled = (prior.pose * result.T_target_source).matrix();
          anchor_pose = anchor_leveled * level2body;
          anchor_covariance = rotateCovarianceToBodyFrame(
            toTranslationFirstCovariance(covariance), level2body.block<3, 3>(0, 0));
        }
      }

      if (!found)
      {
        ROS_WARN("Anchor registration failed for all candidates");
        return false;
      }

      if (!anchor_pose.allFinite())
      {
        return false;
      }
      DX_LOG_INFO("relocalization","regis prior success");
      return true;
    }

    /**@brief 运行时局部配准：当前关键帧点云与目标子图
     *@param source_cloud 当前关键帧点云（当前 sensor 系）
     *@param initial_pose 初始位姿
     *@param measurement 配准得到的位姿
     *@param sqrt_information 位姿残差的加权矩阵
     *@param quality 输出配准质量（内点率/RMSE/可观性）
     *@return 配准成功时为 true
     * **/
    bool regisLocal(const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& source_cloud,
                    const Eigen::Matrix4d& initial_pose,
                    Eigen::Matrix4d& measurement,
                    Eigen::MatrixXd& sqrt_information,
                    RegistrationQuality& quality)
    {
      measurement = Eigen::Matrix4d::Identity();
      sqrt_information.resize(0, 6);
      quality = RegistrationQuality();
      if (!initialized_ || !source_cloud || source_cloud->empty() || !initial_pose.allFinite() ||
          prior_map_frames_.empty())
      {
        return false;
      }

      const int target_prior_num = std::max(1, config_server_.get<int>("gicp/target_prior_num", 5));
      const Eigen::Vector3d position = initial_pose.block<3, 1>(0, 3);
      std::vector<std::pair<double, std::size_t>> ranked;
      ranked.reserve(prior_map_frames_.size());
      for (std::size_t i = 0; i < prior_map_frames_.size(); ++i)
      {
        const PriorMapFrame& frame = prior_map_frames_[i];
        if (frame.local_map.empty())
        {
          continue;
        }
        const double distance = (frame.pose.translation() - position).squaredNorm();
        ranked.emplace_back(distance, i);
      }
      if (ranked.empty())
      {
        return false;
      }
      const std::size_t take = std::min(static_cast<std::size_t>(target_prior_num), ranked.size());
      std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(take), ranked.end());
      const PriorMapFrame& anchor = prior_map_frames_[ranked.front().second];

      pcl::PointCloud<pcl::PointXYZI>::Ptr target_cloud(new pcl::PointCloud<pcl::PointXYZI>());
      if (take == 1)
      {
        *target_cloud = anchor.local_map;
      }
      else
      {
        std::size_t total_points = 0;
        for (std::size_t j = 0; j < take; ++j)
        {
          total_points += prior_map_frames_[ranked[j].second].local_map.size();
        }
        target_cloud->reserve(total_points);
        for (std::size_t j = 0; j < take; ++j)
        {
          const PriorMapFrame& prior = prior_map_frames_[ranked[j].second];
          const Eigen::Isometry3d relative = anchor.pose.inverse() * prior.pose;
          pcl::PointCloud<pcl::PointXYZI> transformed;
          pcl::transformPointCloud(prior.local_map, transformed, relative.matrix().cast<float>());
          *target_cloud += transformed;
        }
      }
      DX_LOG_INFO("registration", "regis local target priors={} anchor_index={}", take, ranked.front().second);

      const int num_neighbors = config_server_.get<int>("gicp/num_neighbors", 15);
      const double min_inlier_ratio = config_server_.get<double>("gicp/min_inlier_ratio", 0.5);
      const double min_eigenvalue = config_server_.get<double>("gicp/min_eigenvalue", 1.0e-6);
      const double max_condition = config_server_.get<double>("gicp/max_condition", 1.0e8);
      const double scan2map_weight = config_server_.get<double>("gicp/scan2map_weight", 20.0);
      const double max_rmse = config_server_.get<double>("gicp/max_rmse", 0.2);

      try
      {
        const auto source_preprocessed = small_gicp::preprocess_points(
          toPointVector(*source_cloud), setting_.downsampling_resolution, num_neighbors, setting_.num_threads);
        const auto target_preprocessed = small_gicp::preprocess_points(
          toPointVector(*target_cloud), setting_.downsampling_resolution, num_neighbors, setting_.num_threads);
        if (!source_preprocessed.first || !target_preprocessed.first ||
            source_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors) ||
            target_preprocessed.first->size() <= static_cast<std::size_t>(num_neighbors))
        {
          return false;
        }

        Eigen::Isometry3d init = Eigen::Isometry3d::Identity();
        init.matrix() = anchor.pose.inverse().matrix() * initial_pose;
        const small_gicp::RegistrationResult result = small_gicp::align(
          *target_preprocessed.first, *source_preprocessed.first, *target_preprocessed.second, init, setting_);
        if (!result.converged)
        {
          DX_LOG_ERROR("regisLocal", "regis local not converged !!!");
          return false;
        }

        const double inlier_ratio =
          static_cast<double>(result.num_inliers) / static_cast<double>(source_preprocessed.first->size());
        if (inlier_ratio < min_inlier_ratio)
        {
          DX_LOG_WARN("relocalization", "regis local rejected: inlier_ratio={:.4f} min_inlier_ratio={:.4f}", inlier_ratio, min_inlier_ratio);
          return false;
        }

        measurement = (anchor.pose * result.T_target_source).matrix();
        if (!measurement.allFinite())
        {
          return false;
        }

        const double rmse = calculateGeometricRmse(result, *source_preprocessed.first, *target_preprocessed.second);

        if (!std::isfinite(rmse) || rmse > max_rmse)
        {
          DX_LOG_WARN("relocalization", "regis local rejected: rmse={:.4f} max_rmse={:.4f}", rmse, max_rmse);
          return false;
        }

        const Eigen::Matrix<double, 6, 6> information = 0.5 * (result.H + result.H.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
        if (solver.info() != Eigen::Success)
        {
          return false;
        }

        const double max_eigenvalue = solver.eigenvalues().maxCoeff();
        const double observed_min_eigenvalue = solver.eigenvalues().minCoeff();
        if (max_eigenvalue <= 0.0)
        {
          return false;
        }
        const double threshold = std::max(min_eigenvalue, max_eigenvalue / max_condition);
        std::vector<int> observable;
        observable.reserve(6);
        for (int i = 0; i < 6; ++i)
        {
          if (solver.eigenvalues()(i) > threshold)
          {
            observable.push_back(i);
          }
        }
        if (observable.empty())
        {
          return false;
        }

        sqrt_information.resize(static_cast<Eigen::Index>(observable.size()), 6);
        for (std::size_t row = 0; row < observable.size(); ++row)
        {
          const int i = observable[row];
          sqrt_information.row(static_cast<Eigen::Index>(row)) =
            scan2map_weight * std::sqrt(solver.eigenvalues()(i) / max_eigenvalue) * solver.eigenvectors().col(i).transpose();
        }

        quality.ok = true;
        quality.inlier_ratio = inlier_ratio;
        quality.rmse = rmse;
        quality.min_eigenvalue = observed_min_eigenvalue;
        quality.condition = observed_min_eigenvalue > 0.0
                              ? max_eigenvalue / observed_min_eigenvalue
                              : std::numeric_limits<double>::infinity();
        DX_LOG_INFO("registration",
                    "ok: {} ; inlier_ratio: {:.3f} ; rmse: {:.3f} ; min_eigenvalue: {:.3e} ; condition: {:.3e}",
                    quality.ok, quality.inlier_ratio, quality.rmse, quality.min_eigenvalue, quality.condition);
        DX_LOG_INFO("registration", "regis local success");
        return quality.ok;
      }
      catch (const std::exception& ex)
      {
        ROS_WARN("Local GICP failed: %s", ex.what());
        return false;
      }
    }

  private:
    static cv::Mat1b makeIrisMap(const pcl::PointCloud<pcl::PointXYZI>& cloud,
                                 const float elev_min_deg, const float elev_max_deg)
    {
      cv::Mat1b iris_map = cv::Mat1b::zeros(80, 360);
      const float elev_span = elev_max_deg - elev_min_deg;
      for (const auto& point : cloud.points)
      {
        const float dis = std::sqrt(point.x * point.x + point.y * point.y);
        const float elev = std::atan2(point.z, dis) * 180.0f / static_cast<float>(M_PI);
        const float yaw = std::atan2(point.y, point.x) * 180.0f / static_cast<float>(M_PI) + 180.0f;
        const int q_dis = std::min(std::max(static_cast<int>(std::floor(dis)), 0), 79);
        int q_arc = 0;
        if (elev_span > 0.0f)
        {
          q_arc = static_cast<int>(std::floor((elev - elev_min_deg) / elev_span * 8.0f));
        }
        const int q_yaw = std::min(std::max(static_cast<int>(std::floor(yaw + 0.5f)), 0), 359);
        q_arc = std::min(std::max(q_arc, 0), 7);
        iris_map.at<uint8_t>(q_dis, q_yaw) |= static_cast<uint8_t>(1 << q_arc);
      }
      return iris_map;
    }

    bool loadIrisDatabase()
    {
      std::string db_path = config_server_.get<std::string>("iris/db_path", "");
      if (db_path.empty())
      {
        const std::string sc_db_path = config_server_.get<std::string>("scan_context/db_path", "");
        if (sc_db_path.empty())
        {
          DX_LOG_ERROR("relocalization", "iris database path is empty");
          return false;
        }
        db_path = (std::filesystem::path(sc_db_path).parent_path() / "iris_db.bin").string();
      }

      std::ifstream in(db_path, std::ios::binary);
      if (!in.is_open())
      {
        DX_LOG_ERROR("relocalization", "failed to open iris database: {}", db_path);
        return false;
      }

      char magic[8]{};
      uint32_t version = 0, rows = 0, cols = 0, dtype = 0;
      int32_t nscale = 0, match_num = 0;
      uint64_t num_frames = 0;
      double min_wave_length = 0.0, mult = 0.0, sigma_onf = 0.0;
      double elev_min_deg = 0.0, elev_max_deg = 0.0;
      double reserved[3]{};

      in.read(magic, sizeof(magic));
      in.read(reinterpret_cast<char*>(&version), sizeof(version));
      in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
      in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
      in.read(reinterpret_cast<char*>(&dtype), sizeof(dtype));
      in.read(reinterpret_cast<char*>(&nscale), sizeof(nscale));
      in.read(reinterpret_cast<char*>(&match_num), sizeof(match_num));
      in.read(reinterpret_cast<char*>(&num_frames), sizeof(num_frames));
      in.read(reinterpret_cast<char*>(&min_wave_length), sizeof(min_wave_length));
      in.read(reinterpret_cast<char*>(&mult), sizeof(mult));
      in.read(reinterpret_cast<char*>(&sigma_onf), sizeof(sigma_onf));
      in.read(reinterpret_cast<char*>(&elev_min_deg), sizeof(elev_min_deg));
      in.read(reinterpret_cast<char*>(&elev_max_deg), sizeof(elev_max_deg));
      in.read(reinterpret_cast<char*>(reserved), sizeof(reserved));
      if (!in)
      {
        DX_LOG_ERROR("relocalization", "truncated iris database header: {}", db_path);
        return false;
      }

      const int expected_nscale = std::max(1, config_server_.get<int>("iris/nscale", 4));
      const int expected_min_wave = std::max(1, config_server_.get<int>("iris/minWaveLength", 18));
      const double expected_mult = config_server_.get<double>("iris/mult", 1.6);
      const double expected_sigma = config_server_.get<double>("iris/sigmaOnf", 0.75);
      const int expected_match_num = std::max(1, config_server_.get<int>("iris/matchNum", 50));
      const bool header_invalid =
        std::string(magic, 6) != "DXIRDB" || version != 1 || rows != 80 || cols != 360 || dtype != 0 ||
        nscale != expected_nscale || match_num != expected_match_num ||
        std::abs(min_wave_length - static_cast<double>(expected_min_wave)) > 1.0e-9 ||
        std::abs(mult - expected_mult) > 1.0e-9 ||
        std::abs(sigma_onf - expected_sigma) > 1.0e-9 ||
        !std::isfinite(elev_min_deg) || !std::isfinite(elev_max_deg) || elev_max_deg <= elev_min_deg;
      if (header_invalid)
      {
        DX_LOG_ERROR("relocalization", "invalid iris database header: {}", db_path);
        return false;
      }

      const std::size_t img_bytes = static_cast<std::size_t>(rows) * cols;
      const std::size_t t_rows = static_cast<std::size_t>(2 * nscale) * rows;
      const std::size_t tm_bytes = t_rows * cols;
      const std::size_t total_frames = prior_map_frames_.size();
      iris_features_.assign(total_frames, LidarIris::FeatureDesc{});
      iris_feature_valid_.assign(total_frames, false);

      std::vector<std::uint8_t> img_buffer(img_bytes);
      std::vector<std::uint8_t> t_buffer(tm_bytes);
      std::vector<std::uint8_t> m_buffer(tm_bytes);
      std::size_t loaded = 0;
      std::size_t skipped = 0;
      for (uint64_t f = 0; f < num_frames; ++f)
      {
        uint32_t index = 0;
        double pose[16]{};
        in.read(reinterpret_cast<char*>(&index), sizeof(index));
        in.read(reinterpret_cast<char*>(pose), sizeof(pose));
        in.read(reinterpret_cast<char*>(img_buffer.data()), static_cast<std::streamsize>(img_bytes));
        in.read(reinterpret_cast<char*>(t_buffer.data()), static_cast<std::streamsize>(tm_bytes));
        in.read(reinterpret_cast<char*>(m_buffer.data()), static_cast<std::streamsize>(tm_bytes));
        if (!in)
        {
          DX_LOG_ERROR("relocalization", "truncated iris database: {}", db_path);
          return false;
        }
        if (index >= total_frames || prior_map_frames_[index].local_map.empty())
        {
          ++skipped;
          continue;
        }
        cv::Mat1b img(static_cast<int>(rows), static_cast<int>(cols));
        std::memcpy(img.data, img_buffer.data(), img_bytes);
        cv::Mat1b T(static_cast<int>(t_rows), static_cast<int>(cols));
        std::memcpy(T.data, t_buffer.data(), tm_bytes);
        cv::Mat1b M(static_cast<int>(t_rows), static_cast<int>(cols));
        std::memcpy(M.data, m_buffer.data(), tm_bytes);
        iris_features_[index].img = img;
        iris_features_[index].T = T;
        iris_features_[index].M = M;
        iris_feature_valid_[index] = true;
        ++loaded;
      }

      iris_elev_min_deg_ = static_cast<float>(elev_min_deg);
      iris_elev_max_deg_ = static_cast<float>(elev_max_deg);
      iris_loaded_ = loaded > 0;
      DX_LOG_INFO("relocalization", "iris database loaded frames={} skipped={} path={}", loaded, skipped, db_path);
      return iris_loaded_;
    }

    struct AnchorQuality
    {
      double rmse = std::numeric_limits<double>::infinity();
      double min_eigenvalue = 0.0;
      double condition = std::numeric_limits<double>::infinity();
      double inlier_ratio = 0.0;
    };

    /**@brief 根据配准质量，判断是否需要将current锚点换成candidate锚点
     *@param candidate 候选锚点配准质量
     *@param current 当前锚点配准质量
     *@param has_current 当前是否有候选通过
     *@param min_inlier_ratio 最低内点率阈值
     *@param rmse_tolerance 最高均方根误差阈值
     *@param eigenvalue_tolerance 最低特征值阈值
     *@param condition_tolerance 最低条件数阈值
     *@return 需要交换最优候选时为true
     * **/
    static bool shouldReplaceAnchor(const AnchorQuality& candidate, const AnchorQuality& current, const bool has_current,
                               const double min_inlier_ratio, const double rmse_tolerance,
                               const double eigenvalue_tolerance, const double condition_tolerance)
    {
      if (candidate.inlier_ratio < min_inlier_ratio) //内点率小于阈值
      {
        return false;
      }
      if (!has_current)
      {
        return true;
      }

      if (std::abs(candidate.rmse - current.rmse) > rmse_tolerance) //对比rmse
      {
        return candidate.rmse < current.rmse;
      }

      const double eigenvalue_denom = std::max({std::abs(candidate.min_eigenvalue), std::abs(current.min_eigenvalue), 1.0e-12});
      if (std::abs(candidate.min_eigenvalue - current.min_eigenvalue) / eigenvalue_denom > eigenvalue_tolerance) //对比特征值
      {
        return candidate.min_eigenvalue > current.min_eigenvalue;
      }

      const double condition_denom = std::max({std::abs(candidate.condition), std::abs(current.condition), 1.0e-12});
      if (std::abs(candidate.condition - current.condition) / condition_denom > condition_tolerance) //对比条件数
      {
        return candidate.condition < current.condition;
      }

      return false;
    }

    [[nodiscard]]double calculateGeometricRmse(const small_gicp::RegistrationResult& result,
                                  const small_gicp::PointCloud& source,
                                  const small_gicp::KdTree<small_gicp::PointCloud>& target_tree) const
    {
      const double max_distance = setting_.max_correspondence_distance;
      if (!result.T_target_source.matrix().allFinite() || !std::isfinite(max_distance) || max_distance < 0.0)
      {
        return std::numeric_limits<double>::infinity();
      }

      const double max_squared_distance = max_distance * max_distance;
      if (!std::isfinite(max_squared_distance))
      {
        return std::numeric_limits<double>::infinity();
      }

      double sum_squared_distances = 0.0;
      std::size_t num_inliers = 0;
      for (std::size_t i = 0; i < source.size(); ++i)
      {
        const Eigen::Vector4d transformed_point = result.T_target_source * source.point(i);
        std::size_t target_index = 0;
        double squared_distance = 0.0;
        if (target_tree.nearest_neighbor_search(transformed_point, &target_index, &squared_distance) == 0 ||
            !std::isfinite(squared_distance) || squared_distance > max_squared_distance)
        {
          continue;
        }

        sum_squared_distances += squared_distance;
        ++num_inliers;
      }

      if (num_inliers == 0 || !std::isfinite(sum_squared_distances))
      {
        return std::numeric_limits<double>::infinity();
      }
      return std::sqrt(sum_squared_distances / static_cast<double>(num_inliers));
    }

    bool validateAnchorObservability(const small_gicp::RegistrationResult& result,
                                     Eigen::Matrix<double, 6, 6>& covariance,
                                     double& min_eigenvalue_out,
                                     double& condition_out) const
    {
      covariance.setZero();
      min_eigenvalue_out = 0.0;
      condition_out = std::numeric_limits<double>::infinity();
      if (!result.H.allFinite())
      {
        ROS_WARN("Information matrix contains non-finite values");
        return false;
      }

      const Eigen::Matrix<double, 6, 6> information = 0.5 * (result.H + result.H.transpose());
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
      if (solver.info() != Eigen::Success)
      {
        ROS_WARN("Failed to decompose information matrix");
        return false;
      }

      const double min_eigenvalue = solver.eigenvalues().minCoeff();
      const double max_eigenvalue = solver.eigenvalues().maxCoeff();
      const double min_threshold = config_server_.get<double>("gicp/min_eigenvalue", 1.0e-6);
      const double max_condition = config_server_.get<double>("gicp/max_condition", 1.0e8);
      const double condition = min_eigenvalue > 0.0
                                 ? max_eigenvalue / min_eigenvalue
                                 : std::numeric_limits<double>::infinity();

      if (!std::isfinite(min_eigenvalue) || !std::isfinite(max_eigenvalue) || min_eigenvalue <= min_threshold)
      {
        ROS_WARN("Information matrix is rank deficient (min eigenvalue %.3e)", min_eigenvalue);
        return false;
      }
      if (max_eigenvalue <= 0.0 || max_eigenvalue / min_eigenvalue > max_condition)
      {
        ROS_WARN("Information matrix is ill-conditioned (condition %.3e)", max_eigenvalue / min_eigenvalue);
        return false;
      }

      min_eigenvalue_out = min_eigenvalue;
      condition_out = max_eigenvalue / min_eigenvalue;

      Eigen::Matrix<double, 6, 6> candidate = information.inverse();
      if (!candidate.allFinite())
      {
        ROS_WARN("Covariance contains non-finite values");
        return false;
      }

      Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> covariance_solver(candidate);
      if (covariance_solver.info() != Eigen::Success || covariance_solver.eigenvalues().minCoeff() <= 0.0)
      {
        ROS_WARN("Covariance is not positive definite");
        return false;
      }

      covariance = 0.5 * (candidate + candidate.transpose());
      return true;
    }

    static Eigen::Matrix<double, 6, 6> toTranslationFirstCovariance(const Eigen::Matrix<double, 6, 6>& covariance)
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

    static Eigen::Matrix<double, 6, 6> rotateCovarianceToBodyFrame(
      const Eigen::Matrix<double, 6, 6>& covariance_level, const Eigen::Matrix3d& R_level_body)
    {
      const Eigen::Matrix3d R_body_level = R_level_body.transpose();
      Eigen::Matrix<double, 6, 6> transform = Eigen::Matrix<double, 6, 6>::Zero();
      transform.block<3, 3>(0, 0) = R_body_level;
      transform.block<3, 3>(3, 3) = R_body_level;
      const Eigen::Matrix<double, 6, 6> rotated = transform * covariance_level * transform.transpose();
      return 0.5 * (rotated + rotated.transpose());
    }

    static bool poseToIsometry(const geometry_msgs::Pose& pose, Eigen::Isometry3d& isometry)
    {
      Eigen::Quaterniond rotation(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
      if (!rotation.coeffs().allFinite() || rotation.norm() <= 1.0e-12)
      {
        return false;
      }
      rotation.normalize();

      isometry = Eigen::Isometry3d::Identity();
      isometry.linear() = rotation.toRotationMatrix();
      isometry.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
      return isometry.matrix().allFinite();
    }

    static std::vector<Eigen::Vector3f> toPointVector(const pcl::PointCloud<pcl::PointXYZI>& cloud)
    {
      std::vector<Eigen::Vector3f> points;
      points.reserve(cloud.size());
      for (const auto& point : cloud.points)
      {
        if (std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))
        {
          points.emplace_back(point.x, point.y, point.z);
        }
      }
      return points;
    }

    std::vector<PriorMapFrame>& prior_map_frames_;
    ConfigServer& config_server_;
    const tf2_ros::Buffer& tf_buffer_;
    mutable LidarIris iris_;
    bool use_iris_ = false;
    bool iris_loaded_ = false;
    float iris_elev_min_deg_ = -24.0f;
    float iris_elev_max_deg_ = 8.0f;
    std::vector<LidarIris::FeatureDesc> iris_features_;
    std::vector<bool> iris_feature_valid_;
    ros::Publisher regis_source_pub_;
    ros::Publisher regis_target_pub_;
    small_gicp::RegistrationSetting setting_;
    bool initialized_ = false;
  };
}

#endif //DX_LOCALIZATION_REGIS_FACTOR_HPP
