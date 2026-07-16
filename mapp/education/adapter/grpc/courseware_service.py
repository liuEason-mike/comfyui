from marmot.mapp.education.model.courseware import Courseware
import marmot.mapp.education.adapter.grpc.proto.courseware_pb2 as courseware_pb2
import marmot.mapp.education.adapter.grpc.proto.courseware_pb2_grpc as courseware_pb2_grpc

class CoursewareServiceServicer(courseware_pb2_grpc.CoursewareServiceServicer):
    def ProcessCourseware(self, request, context):
        try:
            courseware = Courseware(request.pptx_path, request.output_dir)
            result = courseware.process()

            response = courseware_pb2.CoursewareResponse()
            for item in result:
                slide = courseware_pb2.Slide(
                    notes=item["notes"],
                    pic_address=item["picAddress"]
                )
                response.slides.append(slide)

            return response
        except Exception as e:
            return courseware_pb2.CoursewareResponse()
