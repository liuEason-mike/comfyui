from flask import request


class MFetchController:
    def parse_params(self):
        """
        解析查询参数
        """
        # 获取并解析嵌套查询参数
        query_params = request.args.to_dict(flat=False)

        # 解析 filter 参数
        filters = {}
        for key, value in query_params.items():
            if key.startswith("filter[") and key.endswith("]"):
                # 提取字段名（去除 filter[ 和 ] 部分）
                nested_key = key[7:-1]  # 截取 "filter[" 和 "]" 之间的部分
                filters[nested_key] = value[0] if isinstance(value, list) else value

        # 获取排序、分页参数
        sort = request.args.get("sort", default="")  # 排序条件
        page = request.args.get("page", default=1, type=int)  # 页码
        size = request.args.get("size", default=20, type=int)  # 每页数量

        return filters, sort, page, size
