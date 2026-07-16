FROM busybox:1.37

# 创建一个数据目录，存放 marnot 代码等内容
VOLUME /marmot

# 将 marmot 代码复制到容器的 /marmot 目录
COPY . /marmot

RUN chown -R 33:33 /marmot


