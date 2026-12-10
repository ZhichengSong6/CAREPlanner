  // F2-1 independent certificate. Only exact, native UNKNOWN centers owned by
  // this signoff/execution may receive the approved initial-point exception.
  std::mutex f2_mutex_;
  std::map<unsigned long long,boost::property_tree::ptree> f2_execution_;
  ros::Subscriber f2_execution_sub_;
  std::map<unsigned long long,std::map<CandidateKey,double>> f2_observed_;
  std::map<unsigned long long,std::set<CandidateKey>> f2_exited_;
  std::string f2_last_reason_="off";
  bool f2_kinematics_ready_=false;
  double f2_translation_bound_=0.;
  std::vector<std::vector<bool>> f2_active_;

  void f2Log(const std::string& json) const {
    const char* path=std::getenv("CARE_F2_ESCAPE_EVIDENCE_FILE");if(!path || !*path)return;
    std::string node=ros::this_node::getName();std::replace(node.begin(),node.end(),'/','_');
    std::ofstream stream(std::string(path)+node+".jsonl",std::ios::app);
    stream<<json<<'\n';if(!stream)ROS_ERROR("F2 escape diagnostic stream unavailable");
  }
  void f2Execution(const std_msgs::StringConstPtr& msg) {
    if(!care_f2::escapeEnabled() || !msg || msg->data.size()>256*1024)return;
    try {
      boost::property_tree::ptree t;std::istringstream in(msg->data);boost::property_tree::read_json(in,t);
      const auto stamp=t.get<unsigned long long>("audit_stamp_ns");
      if(t.get<int>("schema")!=32 || !stamp || !t.get<unsigned long long>("execution_owner_ns"))return;
      std::lock_guard<std::mutex> lock(f2_mutex_);f2_execution_[stamp]=t;
      while(f2_execution_.size()>64)f2_execution_.erase(f2_execution_.begin());
    }catch(...){return;}
  }
  bool f2Owned(const trajectory_msgs::JointTrajectory& trajectory,boost::property_tree::ptree* out) {
    if(!care_f2::escapeEnabled() || initial_shell_recovery_enabled_)return false;
    std::lock_guard<std::mutex> lock(f2_mutex_);
    auto it=f2_execution_.find(trajectory.header.stamp.toNSec());
    if(it==f2_execution_.end() || it->second.get<std::string>("audit_content_sha256","")!=care_f2::contentHash(trajectory))return false;
    *out=it->second;return true;
  }
  void f2AppendOwned(const trajectory_msgs::JointTrajectory& trajectory,std::vector<SweepVoxel>* voxels) {
    boost::property_tree::ptree owned;if(!f2Owned(trajectory,&owned))return;
    try {
      for(const auto& item:owned.get_child("points")) {
        std::vector<double> p;for(const auto& x:item.second.get_child("point"))p.push_back(x.second.get_value<double>());
        if(p.size()!=3)return;Eigen::Vector3d point(p[0],p[1],p[2]);
        if(!point.allFinite() || point.cwiseAbs().maxCoeff()>1e6)return;
        if(std::none_of(voxels->begin(),voxels->end(),[&](const SweepVoxel& v){return candidateKey(v.point_base)==candidateKey(point);})) {
          SweepVoxel v;v.point_base=point;v.link_name="owned_initial_escape";v.source_type="owned_initial_escape";
          voxels->push_back(v);
        }
      }
    }catch(...){return;}
  }
  void f2ObserveOwned(const trajectory_msgs::JointTrajectory& trajectory,const std::vector<SweepVoxel>& voxels,
      const care_confidence_map::QueryConfidence& confidence,std::map<CandidateKey,Candidate>* candidates) {
    boost::property_tree::ptree owned;if(!f2Owned(trajectory,&owned))return;
    try {
      const auto owner=owned.get<unsigned long long>("execution_owner_ns");
      Eigen::VectorXd actual;ros::Time stamp;
      const bool state_ok=f2State(&actual,&stamp,false);
      std::vector<care_confidence_map::VbcPrimitiveFrame> frames;std::string error;
      const bool fk_ok=state_ok && primitive_model_.computeTrajectory(evaluator_,{actual},&frames,&error);
      const auto& response=confidence.response;
      for(const auto& item:owned.get_child("points")) {
        std::vector<double> p;for(const auto& x:item.second.get_child("point"))p.push_back(x.second.get_value<double>());
        if(p.size()!=3)return;Eigen::Vector3d point(p[0],p[1],p[2]);
        if(!point.allFinite() || point.cwiseAbs().maxCoeff()>1e6)return;
        const auto key=candidateKey(point);if(f2_exited_[owner].count(key))continue;
        const auto found=std::find_if(voxels.begin(),voxels.end(),[&](const SweepVoxel& v){return candidateKey(v.point_base)==key;});
        const std::size_t k=std::distance(voxels.begin(),found);
        const bool map_ok=found!=voxels.end() && response.evidence_occupancy.size()==voxels.size() &&
            response.inside_map[k] && response.evidence_instance==owned.get<std::string>("map_instance") &&
            !response.evidence_stamp.isZero() && ros::Time::now()>=response.evidence_stamp &&
            (ros::Time::now()-response.evidence_stamp).toSec()<=.05;
        double d=-1.;if(fk_ok){d=1e9;for(const auto& body:frames.front().primitives)d=std::min(d,supportDistance(body,point));d-=care_f2::MonotoneProof::error_m();}
        const bool known_free=map_ok && response.evidence_occupancy[k]<=.5 && response.confidence[k]>frontier_confidence_threshold_;
        if((fk_ok && d>=.020) || known_free) {
          f2_exited_[owner].insert(key);
          std::ostringstream log;log<<"{\"event\":\"exit\",\"owner_ns\":\""<<owner<<"\",\"point\":["
              <<care_confidence_map::evidenceNumber(point.x())<<','<<care_confidence_map::evidenceNumber(point.y())<<','
              <<care_confidence_map::evidenceNumber(point.z())<<"],\"clearance_m\":"<<care_confidence_map::evidenceNumber(d)
              <<",\"known_free\":"<<(known_free?"true":"false")<<",\"ros_ns\":\""<<ros::Time::now().toNSec()<<"\"}";
          f2Log(log.str());continue;
        }
        auto& c=(*candidates)[key];c.point_base=point;c.initial_support_unknown=true;
        c.initial_support_distance_m=d;c.f2_owned_required=true;
        c.source_type="owned_initial_escape";c.link_name="owned_initial_escape";
        c.sweep_eval_timestep=c.sweep_original_timestep=0;c.sweep_time_s=0.;
        c.primitive_signed_distance_m=d;c.candidate_margin_m=item.second.get<double>("floor_m");
        if(fk_ok)for(const auto& body:frames.front().primitives)
          if(supportDistance(body,point)<=d+2.*care_f2::MonotoneProof::error_m()) {
            c.link_name=body.link_name;c.source_collision_name=body.collision_name;c.source_collision_index=body.collision_index;
          }
        const double first=item.second.get<double>("start_m");
        if(!f2_observed_[owner].count(key))f2_observed_[owner][key]=first;
        if(map_ok && fk_ok && response.evidence_occupancy[k]<=.5 &&
            response.confidence[k]<=frontier_confidence_threshold_ &&
            care_f2::noObservedRegression(d,f2_observed_[owner][key],item.second.get<double>("floor_m")))
          f2_observed_[owner][key]=d;
        // Any missing/malformed state or regression leaves this forced owned
        // candidate uncertified; native execution VBC therefore brakes.
      }
      while(f2_observed_.size()>64)f2_observed_.erase(f2_observed_.begin());
    }catch(...){return;}
  }
  bool f2Kinematics() {
    if(f2_kinematics_ready_)return true;
    const auto model=urdf::parseURDFFile(primitive_urdf_file_);
    if(!model)return false;
    double largest_chain=0.;
    for(const auto& entry:model->joints_) {
      const auto& j=*entry.second;
      if(j.type!=urdf::Joint::FIXED && j.type!=urdf::Joint::REVOLUTE && j.type!=urdf::Joint::CONTINUOUS)return false;
      if(j.type!=urdf::Joint::FIXED && std::abs(Eigen::Vector3d(j.axis.x,j.axis.y,j.axis.z).norm()-1.)>1e-9)return false;
    }
    std::vector<std::vector<bool>> active;
    for(const auto& body:primitive_model_.primitives()) {
      std::vector<bool> mask(7,false);double chain=0.;auto link=model->getLink(body.link_name);
      if(!link)return false;
      while(link && link->parent_joint) {
        const auto& joint=*link->parent_joint;
        chain+=Eigen::Vector3d(joint.parent_to_joint_origin_transform.position.x,
            joint.parent_to_joint_origin_transform.position.y,joint.parent_to_joint_origin_transform.position.z).norm();
        const auto& name=joint.name;
        const auto& names=evaluator_.activeJointNames();
        auto it=std::find(names.begin(),names.end(),name);
        if(it!=names.end())mask[std::distance(names.begin(),it)]=true;
        link=link->getParent();
      }
      active.push_back(mask);largest_chain=std::max(largest_chain,chain);
    }
    f2_translation_bound_=largest_chain;f2_active_=active;f2_kinematics_ready_=true;return true;
  }
  bool f2State(Eigen::VectorXd* q,ros::Time* stamp,bool stationary=true) {
    sensor_msgs::JointStateConstPtr m;
    {std::lock_guard<std::mutex> lock(mutex_);m=latest_measured_;}
    const auto now=ros::Time::now();
    if(!m || m->header.stamp.isZero() || now<m->header.stamp || (now-m->header.stamp).toSec()>.05 ||
       m->name.size()!=7 || m->position.size()!=7 || m->velocity.size()!=7)return false;
    q->resize(7);
    for(int j=0;j<7;++j) {
      const auto& name=evaluator_.activeJointNames()[j];
      if(std::count(m->name.begin(),m->name.end(),name)!=1)return false;
      const auto k=std::distance(m->name.begin(),std::find(m->name.begin(),m->name.end(),name));
      (*q)[j]=m->position[k];
      // The initial implementation admits only a stationary onset. It does
      // not replace the production brake model or claim a tracking bound.
      if(!std::isfinite(m->velocity[k]) || (stationary && std::abs(m->velocity[k])>1e-6))return false;
    }
    *stamp=m->header.stamp;return q->allFinite();
  }
  bool f2Certify(std::vector<Candidate>* candidates,
      const std::vector<Eigen::VectorXd>& q,const std::vector<Eigen::VectorXd>& curves,
      const trajectory_msgs::JointTrajectory& trajectory,const std::string& source,
      const care_confidence_map::QueryConfidence& confidence,const std::vector<SweepVoxel>& voxels,bool shell_eligible) {
    if(!care_f2::escapeEnabled())return false;
    f2_last_reason_="not_eligible";
    if(whole_voxel_support_ || geometry_backend_!="primitive" || source!="predicted" || q.empty())return false;
    const bool signoff=initial_shell_recovery_enabled_;
    boost::property_tree::ptree owned;
    if(signoff) {
      if(!shell_eligible)return false;
    }else {
      std::lock_guard<std::mutex> lock(f2_mutex_);
      auto it=f2_execution_.find(trajectory.header.stamp.toNSec());
      if(it==f2_execution_.end())return false;
      owned=it->second;
      if(owned.get<std::string>("audit_content_sha256","")!=care_f2::contentHash(trajectory) ||
          owned.get<std::string>("map_instance","")!=confidence.response.evidence_instance)return false;
    }
    const auto begin=ros::WallTime::now();
    auto reject=[&](const std::string& reason){
      f2_last_reason_=reason;
      std::ostringstream log;log<<"{\"event\":\"rejected\",\"reason\":\""<<reason
          <<"\",\"trajectory_stamp_ns\":\""<<current_eval_stamp_ns_<<"\",\"ros_ns\":\""<<ros::Time::now().toNSec()<<"\"}";
      f2Log(log.str());
      ROS_INFO_STREAM("[F2_ESCAPE] accepted=0 reason="<<reason<<" trajectory_stamp_ns="<<current_eval_stamp_ns_
          <<" wall_ms="<<wallMs(begin));return false;};
    if(confidence.response.evidence_instance.empty() || confidence.response.evidence_stamp.isZero() ||
        ros::Time::now()<confidence.response.evidence_stamp ||
        (ros::Time::now()-confidence.response.evidence_stamp).toSec()>.05)return reject("map_not_fresh");
    Eigen::VectorXd actual;ros::Time measured_stamp;
    if(!f2State(&actual,&measured_stamp,signoff))return reject("stationary_fresh_onset_unavailable");
    if(signoff && (actual.array()!=q.front().array()).any())return reject("held_start_reference_mismatch");
    if(!f2Kinematics())return reject("URDF_bound_unavailable");
    std::vector<care_confidence_map::VbcPrimitiveFrame> initial;
    std::string error;
    if(!primitive_model_.computeTrajectory(evaluator_,{actual},&initial,&error))return reject("initial_FK");
    std::set<CandidateKey> actual_unknown;
    std::set<CandidateKey> native_known;
    const auto& response=confidence.response;
    if(response.evidence_occupancy.size()!=voxels.size())return reject("map_class_missing");
    for(std::size_t i=0;i<voxels.size();++i)
      if(response.inside_map[i] && response.confidence[i]<=frontier_confidence_threshold_ &&
          (signoff?response.current_visibility[i]<=.5:true) && response.evidence_occupancy[i]>=0. && response.evidence_occupancy[i]<=.5)
        actual_unknown.insert(candidateKey(voxels[i].point_base));
      else if(response.inside_map[i] && response.evidence_occupancy[i]>=0. &&
          response.evidence_occupancy[i]<=.5 && response.confidence[i]>frontier_confidence_threshold_)
        native_known.insert(candidateKey(voxels[i].point_base));
    std::map<CandidateKey,double> floors;
    if(!signoff) {
      try {for(const auto& item:owned.get_child("points")) {
        std::vector<double> p;for(const auto& x:item.second.get_child("point"))p.push_back(x.second.get_value<double>());
        const double floor=item.second.get<double>("floor_m");
        if(p.size()!=3 || !std::isfinite(floor) || floor<.005 || floor>.010)return reject("execution_point_floor");
        const Eigen::Vector3d point(p[0],p[1],p[2]);
        if(!point.allFinite() || point.cwiseAbs().maxCoeff()>1e6)return reject("execution_point_nonfinite");
        const auto key=candidateKey(point);
        const auto owner=owned.get<unsigned long long>("execution_owner_ns");
        double current=1e9;
        for(const auto& body:initial.front().primitives)current=std::min(current,supportDistance(body,point));
        if(current-care_f2::MonotoneProof::error_m()>=.020 || (native_known.count(key) && confidence.response.evidence_instance==owned.get<std::string>("map_instance"))) {
          if(f2_exited_[owner].insert(key).second) {
            ROS_INFO_STREAM("[F2_ESCAPE] mode=exit reason=ordinary_floor_or_native_known_restored owner="<<owner
                <<" point="<<point.transpose()<<" clearance_m="<<current);
            std::ostringstream log;log<<"{\"event\":\"exit\",\"owner_ns\":\""<<owner<<"\",\"point\":["
                <<care_confidence_map::evidenceNumber(point.x())<<','<<care_confidence_map::evidenceNumber(point.y())<<','
                <<care_confidence_map::evidenceNumber(point.z())<<"],\"clearance_m\":"<<care_confidence_map::evidenceNumber(current)
                <<",\"ros_ns\":\""<<ros::Time::now().toNSec()<<"\"}";f2Log(log.str());
          }
        }
        if(!f2_exited_[owner].count(key))floors[key]=floor;
      }}catch(...){return reject("execution_point_identity");}
    }
    while(f2_exited_.size()>64)f2_exited_.erase(f2_exited_.begin());
    std::vector<std::size_t> selected;
    std::map<std::vector<double>,care_confidence_map::VbcPrimitiveFrame> cache;
    int total_fk=0;std::ostringstream points;points<<'[';
    for(std::size_t i=0;i<candidates->size();++i) {
      const auto& c=candidates->at(i);double d=1e9;
      for(const auto& b:initial.front().primitives)d=std::min(d,supportDistance(b,c.point_base));
      if(d-care_f2::MonotoneProof::error_m()>=.020 || !actual_unknown.count(candidateKey(c.point_base)))continue;
      if(signoff) {
        if(!c.initial_support_unknown || d<.005)return reject("initial_point_below_contract");
      }else if(!floors.count(candidateKey(c.point_base)))continue;
      if(selected.size()>=32)return reject("point_capacity");
      // A live audit is a suffix of an already running owner. Connecting a
      // newer actual state BACK to an older reference is not an issued motion.
      // Certify that exact suffix, and independently check measured progress.
      std::vector<Eigen::VectorXd> full=q,bend=curves;
      if(signoff) {
        full.insert(full.begin(),actual);
        bend.insert(bend.begin(),Eigen::VectorXd::Zero(7));
      }
      care_f2::MonotoneProof proof([&](const Eigen::VectorXd& config,std::vector<double>* result){
        std::vector<double> key(config.data(),config.data()+config.size());
        auto found=cache.find(key);
        if(found==cache.end()) {
          if(++total_fk>4096)return false;
          std::vector<care_confidence_map::VbcPrimitiveFrame> frames;
          if(!primitive_model_.computeTrajectory(evaluator_,{config},&frames,&error))return false;
          found=cache.emplace(key,frames.front()).first;
        }
        for(const auto& b:found->second.primitives)result->push_back(supportDistance(b,c.point_base));
        return true;
      },c.point_base.norm()+f2_translation_bound_,4096,f2_active_);
      const auto r=proof.prove(full,bend,signoff,signoff);
      if(!r.accepted)return reject(r.reason);
      const double floor=signoff?r.floor:floors.at(candidateKey(c.point_base));
      if(r.first<floor)return reject("owned_floor_regressed");
      if(!signoff) {
        const auto owner=owned.get<unsigned long long>("execution_owner_ns");
        const auto key=candidateKey(c.point_base);
        const double observed=d-care_f2::MonotoneProof::error_m();
        if(!care_f2::noObservedRegression(observed,f2_observed_[owner][key],floor))return reject("observed_escape_regressed");
      }
      if(!selected.empty())points<<',';
      points<<"{\"point\":["<<care_confidence_map::evidenceNumber(c.point_base.x())<<','
          <<care_confidence_map::evidenceNumber(c.point_base.y())<<','<<care_confidence_map::evidenceNumber(c.point_base.z())
          <<"],\"floor_m\":"<<care_confidence_map::evidenceNumber(floor)<<",\"start_m\":"
          <<care_confidence_map::evidenceNumber(r.first)<<",\"end_m\":"<<care_confidence_map::evidenceNumber(r.last)<<'}';
      selected.push_back(i);
    }
    if(selected.empty())return reject("no_owned_deficient_point");
    // The proof never extends to a different measured start. Reacquire a fresh
    // sample; exact stationary equality permits later stamp refresh, not drift.
    Eigen::VectorXd fresh;ros::Time fresh_stamp;
    if(!f2State(&fresh,&fresh_stamp,signoff) || (signoff && (fresh.array()!=actual.array()).any()))return reject("onset_changed_during_proof");
    if(!signoff) {
      std::vector<care_confidence_map::VbcPrimitiveFrame> fresh_frames;
      if(!primitive_model_.computeTrajectory(evaluator_,{fresh},&fresh_frames,&error))return reject("fresh_actual_FK");
      const auto owner=owned.get<unsigned long long>("execution_owner_ns");
      for(const auto i:selected) {
        const auto& point=candidates->at(i).point_base;const auto key=candidateKey(point);
        double distance=1e9;
        for(const auto& body:fresh_frames.front().primitives)distance=std::min(distance,supportDistance(body,point));
        distance-=care_f2::MonotoneProof::error_m();
        const double previous=f2_observed_[owner].count(key)?f2_observed_[owner][key]:floors.at(key);
        if(!care_f2::noObservedRegression(distance,previous,floors.at(key)))return reject("fresh_observed_escape_regressed");
      }
      for(const auto i:selected) {
        const auto& point=candidates->at(i).point_base;double distance=1e9;
        for(const auto& body:fresh_frames.front().primitives)distance=std::min(distance,supportDistance(body,point));
        f2_observed_[owner][candidateKey(point)]=distance-care_f2::MonotoneProof::error_m();
      }
    }
    if((ros::Time::now()-confidence.response.evidence_stamp).toSec()>.05)return reject("map_aged_during_proof");
    points<<']';std::ostringstream record;
    record<<"{\"event\":\"certified\",\"mode\":\""<<(signoff?"signoff":"execution_recheck")
        <<"\",\"execution_owner_ns\":\""<<(signoff?0:owned.get<unsigned long long>("execution_owner_ns"))
        <<"\",\"schema\":32,\"kind\":\"stationary_monotone_initial_escape\",\"trajectory_stamp_ns\":\""
        <<trajectory.header.stamp.toNSec()<<"\",\"content_sha256\":\""<<care_f2::contentHash(trajectory)
        <<"\",\"request_session\":\""<<current_context_session_<<"\",\"request_sequence\":"<<current_context_sequence_
        <<",\"map_instance\":\""<<confidence.response.evidence_instance<<"\",\"map_revision\":"<<confidence.response.evidence_revision
        <<",\"map_stamp_ns\":\""<<confidence.response.evidence_stamp.toNSec()<<"\",\"measured_stamp_ns\":\""<<(signoff?fresh_stamp:measured_stamp).toNSec()
        <<"\",\"measured_q\":[";
    for(int j=0;j<7;++j){if(j)record<<',';record<<care_confidence_map::evidenceNumber(actual[j]);}
    record<<"],\"fresh_measured_stamp_ns\":\""<<fresh_stamp.toNSec()<<"\",\"fresh_measured_q\":[";
    for(int j=0;j<7;++j){if(j)record<<',';record<<care_confidence_map::evidenceNumber(fresh[j]);}
    record<<"],\"joint_names\":[";
    for(int j=0;j<7;++j){if(j)record<<',';record<<'"'<<evaluator_.activeJointNames()[j]<<'"';}
    record<<"],\"points\":"<<points.str()<<",\"native_fk_evaluations\":"<<total_fk<<'}';
    for(const auto i:selected)candidates->at(i).initial_shell_certified=true;
    if(signoff) {shell_recovery_count_=selected.size();shell_recovery_evidence_=record.str();}
    f2_last_reason_="certified";f2Log(record.str());
    ROS_INFO_STREAM("[F2_ESCAPE] accepted=1 mode="<<(signoff?"enter":"execution_recheck")<<" trajectory_stamp_ns="
        <<current_eval_stamp_ns_<<" points="<<selected.size()<<" fk="<<total_fk<<" wall_ms="<<wallMs(begin));
    return true;
  }
