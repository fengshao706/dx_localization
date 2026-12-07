//
// Created by wjr on 2026/11/27.
//

#ifndef DX_LOCALIZATION_INITIALIZE_HPP
#define DX_LOCALIZATION_INITIALIZE_HPP

#include <cstdio>
#include <filesystem>
#include <pcl/io/pcd_io.h>
#include "Scancontext/Scancontext.h"
#include "graph/scancontext_factor.hpp"
#include "common/config_server.hpp"
#include "common/state_machine.hpp"
#include "common/types.hpp"

namespace dx_localization
{
  class Initialize
  {
  public:
    Initialize(LocalizationSnapshot& localization_snapshot, ConfigServer& config_server,
               pcl::PointCloud<pcl::PointXYZI>& global_map, std::vector<PriorMapFrame>& prior_map_frames) : localization_snapshot_(localization_snapshot),
                                                              config_server_(config_server), global_map_(global_map), prior_map_frames_(prior_map_frames)
    {
    }

    LocalizationSnapshot stepInitialize()
    {
      loadPrioriMap();
      loadLocalMap();
      return localization_snapshot_;
    }

  private:
    bool loadPrioriMap()
    {
      bool enable = config_server_.get<bool>("map/enable", false);
      std::string global_map_path = config_server_.get<std::string>("map/globalmap_filtered",
                                                                    "/home/wjr/rm/jelly_ws/src/rm_sentry/localization/dx_localization/map/globalmap_filtered.pcd");
      if (enable == true)
      {
        if (pcl::io::loadPCDFile(global_map_path, global_map_) == 0 && !global_map_.empty())
        {
          localization_snapshot_.has_priori_map = true;
          return true;
        }
      }
      localization_snapshot_.has_priori_map = false;
      return false;
    }

    bool loadLocalMap()
    {
      if (config_server_.get<bool>("scan_context/enable",false) == false)
      {
        ROS_WARN("No scan context descriptor !!!");
        return false;
      }
      std::string path = config_server_.get<std::string>("scan_context/db_path","~");
      const std::string default_local_map_dir = std::filesystem::path(path).parent_path().string();
      const std::string local_map_dir = config_server_.get<std::string>("scan_context/local_map_dir", default_local_map_dir);
      std::ifstream in(path, std::ios::binary);
      if (!in.is_open())
      {
        throw std::runtime_error("Failed to open scan context db: " + path);
      }

      char magic[8]{};
      uint32_t version{};
      uint32_t num_rings{};
      uint32_t num_sectors{};
      uint32_t dtype{};
      uint64_t num_frames{};
      double max_radius{};
      double lidar_height{};
      double reserved[4]{};

      in.read(magic, sizeof(magic));
      in.read(reinterpret_cast<char*>(&version), sizeof(version));
      in.read(reinterpret_cast<char*>(&num_rings), sizeof(num_rings));
      in.read(reinterpret_cast<char*>(&num_sectors), sizeof(num_sectors));
      in.read(reinterpret_cast<char*>(&dtype), sizeof(dtype));
      in.read(reinterpret_cast<char*>(&num_frames), sizeof(num_frames));
      in.read(reinterpret_cast<char*>(&max_radius), sizeof(max_radius));
      in.read(reinterpret_cast<char*>(&lidar_height), sizeof(lidar_height));
      in.read(reinterpret_cast<char*>(reserved), sizeof(reserved));

      SCManager sc_manager;
      const bool header_invalid = std::string(magic, 6) != "DXSCDB" || version != 1 || dtype != 1 ||
        num_rings != static_cast<uint32_t>(sc_manager.PC_NUM_RING) ||
        num_sectors != static_cast<uint32_t>(sc_manager.PC_NUM_SECTOR) ||
        max_radius != sc_manager.PC_MAX_RADIUS || lidar_height != sc_manager.LIDAR_HEIGHT;
      if (!in || header_invalid)
      {
        throw std::runtime_error("Invalid scan context db header: " + path);
      }

      const size_t cells = static_cast<size_t>(num_rings) * static_cast<size_t>(num_sectors);
      std::vector<double> buffer(cells);

      prior_map_frames_.clear();
      prior_map_frames_.reserve(static_cast<size_t>(num_frames));

      for (uint64_t i = 0; i < num_frames; ++i)
      {
        uint32_t index{};
        double pose[16]{};

        in.read(reinterpret_cast<char*>(&index), sizeof(index));
        in.read(reinterpret_cast<char*>(pose), sizeof(pose));
        in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(cells * sizeof(double)));
        if (!in)
        {
          throw std::runtime_error("Truncated scan context db: " + path);
        }
        if (index != static_cast<uint32_t>(i))
        {
          throw std::runtime_error("Unexpected scan context frame index: " + path);
        }

        Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
        for (int r = 0; r < 4; ++r)
        {
          for (int c = 0; c < 4; ++c)
          {
            matrix(r, c) = pose[r * 4 + c];
          }
        }

        Eigen::MatrixXd descriptor(static_cast<Eigen::Index>(num_rings), static_cast<Eigen::Index>(num_sectors));
        for (uint32_t r = 0; r < num_rings; ++r)
        {
          for (uint32_t c = 0; c < num_sectors; ++c)
          {
            descriptor(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = buffer[static_cast<size_t>(r) *
              num_sectors + c];
          }
        }

        PriorMapFrame frame;
        frame.pose = Eigen::Isometry3d::Identity();
        frame.pose.matrix() = matrix;
        frame.descriptor = std::move(descriptor);

        char file_name[16];
        std::snprintf(file_name, sizeof(file_name), "%05u.pcd", static_cast<unsigned>(index));
        const std::string pcd_path = (std::filesystem::path(local_map_dir) / file_name).string();
        if (pcl::io::loadPCDFile(pcd_path, frame.local_map) < 0)
        {
          ROS_WARN("Failed to load prior keyframe cloud: %s", pcd_path.c_str());
        }

        prior_map_frames_.push_back(std::move(frame));
      }
      return true;
    }

    ConfigServer& config_server_;
    LocalizationSnapshot& localization_snapshot_;
    pcl::PointCloud<pcl::PointXYZI>& global_map_;
    std::vector<PriorMapFrame>& prior_map_frames_;
  };
}

#endif //DX_LOCALIZATION_INITIALIZE_HPP
