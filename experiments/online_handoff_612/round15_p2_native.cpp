// Read-only P2 witness replay using the production SDF and unified gate.
#include <care_confidence_map/unified_margin.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <iostream>
#include <iomanip>
using namespace care_confidence_map;
int main(int argc,char** argv) {
  if(argc!=2)return 2;
  boost::property_tree::ptree input;boost::property_tree::read_json(argv[1],input);
  VbcPrimitiveFrame frame;
  for(const auto& item:input.get_child("solids")) {
    const auto& row=item.second;VbcPrimitive p;
    p.link_name=row.get<std::string>("link");p.collision_name=row.get<std::string>("name");
    const auto kind=row.get<std::string>("type");
    p.kind=kind=="box"?PrimitiveKind::Box:kind=="cylinder"?PrimitiveKind::Cylinder:PrimitiveKind::Sphere;
    int j=0;for(const auto& v:row.get_child("center"))p.center[j++]=v.second.get_value<double>();
    j=0;for(const auto& v:row.get_child("rotation")){p.rotation(j/3,j%3)=v.second.get_value<double>();++j;}
    j=0;for(const auto& v:row.get_child("half_size"))p.half_size[j++]=v.second.get_value<double>();
    p.radius=row.get<double>("radius");p.half_length=row.get<double>("half_length");frame.primitives.push_back(p);
  }
  UnifiedMargin table;table.load(input.get<std::string>("envelope"),input.get<std::string>("urdf"),
    {"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"},.005);
  const auto dq=Eigen::VectorXd::Zero(7);
  VbcGrid grid{Eigen::Vector3d(-.95,-.95,0.),Eigen::Vector3d(.90,.90,1.10),.05};
  auto cloud=TrackingEvidenceGrid::make(38,38,23,{{-.95,-.95,0.}},.05);
  for(int x=0;x<38;++x)for(int y=0;y<38;++y)for(int z=0;z<23;++z)
    cloud.data[TrackingEvidenceGrid::offset(cloud,x,y,z)]=1;
  std::cout<<std::setprecision(17)<<"[";bool first=true;
  for(const auto& item:input.get_child("cells")) {
    const int id=item.second.get_value<int>(),x=id/(38*23),y=id/23%38,z=id%23;
    const Eigen::Vector3d point(-.95+.05*x,-.95+.05*y,.05*z);
    double best=1e100;std::string owner,solid;
    for(const auto& p:frame.primitives) {
      const double d=p.signedDistance(point);
      if(d<best){best=d;owner=p.link_name;solid=p.collision_name;}
    }
    UnifiedWitness known,unknown;
    const TrackingMargins floors{{"link1",.00075},{"link2",.00075},{"link3",.00075},{"link4",.00075},
      {"wrist_link1",.00075},{"wrist_link2",.00075},{"wrist_link3",.00075}};
    const bool free_ok=unifiedFrame(table,frame,dq,cloud,grid,floors,true,0.,known);
    cloud.data[TrackingEvidenceGrid::offset(cloud,x,y,z)]=0;
    const bool unknown_ok=unifiedFrame(table,frame,dq,cloud,grid,floors,true,0.,unknown);
    cloud.data[TrackingEvidenceGrid::offset(cloud,x,y,z)]=1;
    if(!first)std::cout<<",";first=false;
    std::cout<<"{\"cell\":"<<id<<",\"moving_distance_m\":"<<best<<",\"link\":\""<<owner
      <<"\",\"collision\":\""<<solid<<"\",\"free_pass\":"<<(free_ok?"true":"false")
      <<",\"unknown_pass\":"<<(unknown_ok?"true":"false")<<",\"unknown_witness_link\":\""<<unknown.link
      <<"\",\"unknown_witness_distance_m\":"<<unknown.raw<<"}";
  }
  std::cout<<"]\n";
}
