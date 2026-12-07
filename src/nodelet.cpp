//
// Created by wjr on 2026/11/22.
//

#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.hpp>
#include <memory>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include "../include/common/config_server.hpp"
#include "../include/common/state_machine.hpp"
#include "initialize.hpp"
#include "../include/common/types.hpp"
#include "../include/graph/regis_factor.hpp"
#include "../include/graph/graph_manager.hpp"
#include "../include/graph/scancontext_factor.hpp"
#include "localization_manager.hpp"
#include "key_frame_map.hpp"

namespace dx_localization
{
  class Localization : public nodelet::Nodelet
  {
  public:
    Localization() = default;

    void onInit() override
    {
      const std::string config_file = getPrivateNodeHandle().param<std::string>("config_file", "");
      if (!config_file.empty())
      {
        config_server_.load(config_file);
      }

      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(tf_buffer_);

      Initialize initializer(localization_snapshot, config_server_, global_map_, prior_map_frames_);
      initializer.stepInitialize();

      localization_manager_ = std::make_unique<LocalizationManager>(getPrivateNodeHandle(), config_server_,
                                                                    prior_map_frames_, tf_buffer_);
    }

    LocalizationSnapshot localization_snapshot;

  private:
    ConfigServer config_server_;
    tf2_ros::Buffer tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    std::vector<PriorMapFrame> prior_map_frames_;
    pcl::PointCloud<pcl::PointXYZI> global_map_;
    std::unique_ptr<LocalizationManager> localization_manager_;
  };
}

PLUGINLIB_EXPORT_CLASS(dx_localization::Localization, nodelet::Nodelet)

