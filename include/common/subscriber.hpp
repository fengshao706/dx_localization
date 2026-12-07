//
// Created by wjr on 2026/11/22.
//

#ifndef DX_LOCALIZATION_SUBSCRIBER_HPP
#define DX_LOCALIZATION_SUBSCRIBER_HPP

#include <any>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/Point.h>
#include <sensor_msgs/PointCloud2.h>
#include "config_server.hpp"

namespace dx_localization
{
  class Subscriber
  {
  public:
    enum class TopicId
    {
      ODOMETRY,
      CLOUD_REGISTERED,
      CLOUD_REGISTERED_BODY,
      UWB_POSITION
    };

    template <typename MsgType>
    struct ReturnMsg
    {
      MsgType message;
      ros::Time stamp = ros::Time::now();
    };

    Subscriber(ros::NodeHandle &private_nh, ConfigServer &config_server) : private_nh_(private_nh), config_server_(config_server)
    {
      register_subscriber<nav_msgs::Odometry>(TopicId::ODOMETRY,config_server_.get<std::string>("ros/odometry_topic","/fastlio/odometry"));
      register_subscriber<sensor_msgs::PointCloud2>(TopicId::CLOUD_REGISTERED,config_server_.get<std::string>("ros/cloud_registered_topic","/cloud_registered"));
      register_subscriber<sensor_msgs::PointCloud2>(TopicId::CLOUD_REGISTERED_BODY,config_server_.get<std::string>("ros/cloud_registered_body_topic","/cloud_registered_body"));
      register_subscriber<geometry_msgs::Point>(TopicId::UWB_POSITION,config_server_.get<std::string>("ros/uwb_position_topic","/new_behavior_tree_across_hole/uwb_position"));
      initSubscriber();
    }

    template<typename MsgType>
    ReturnMsg<MsgType> msgGetter(TopicId topic_id)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ReturnMsg<MsgType> return_msg;
      const auto &detail = dir_.at(topic_id);
      if (detail.message.type() == typeid(MsgType))
      {
        return_msg.message = std::any_cast<MsgType>(detail.message);
      }
      return_msg.stamp = detail.stamp;

      return return_msg;
    }

    ros::Time stamp(TopicId topic_id) const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return dir_.at(topic_id).stamp;
    }

  private:
    struct TopicDetail
    {
      std::string topic_name;
      ros::Time stamp = ros::Time::now();
      std::any message;
      std::function<void()> creator;
    };

    template<typename MsgType>
    void register_subscriber(TopicId id ,const std::string &topic_name)
    {
      TopicDetail detail;
      detail.topic_name = topic_name;
      detail.stamp = ros::Time::now();
      detail.creator = [this,id]()
      {
        subscribers_.push_back(private_nh_.subscribe<MsgType>(dir_.at(id).topic_name,
          10,
          [this,id](const typename MsgType::ConstPtr &msg){callback<MsgType>(msg,id);}));
      };

      dir_.emplace(id,std::move(detail));
    };

    template<typename MsgType>
    void callback(const typename MsgType::ConstPtr &msg , TopicId topic_id)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      dir_[topic_id].message = *msg;
      dir_[topic_id].stamp = ros::Time::now();
    }

    void initSubscriber()
    {
      for (auto &temp : dir_)
      {
        temp.second.creator();
      }
    }
    std::map<TopicId,TopicDetail> dir_;
    ros::NodeHandle &private_nh_;
    std::vector<ros::Subscriber> subscribers_;
    ConfigServer &config_server_;
    mutable std::mutex mutex_;
  };
}

#endif //DX_LOCALIZATION_SUBSCRIBER_HPP
