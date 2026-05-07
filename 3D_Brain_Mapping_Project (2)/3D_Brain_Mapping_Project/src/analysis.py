import networkx as nx, numpy as np

pts=np.load('../data/converted_pointcloud/sample.npy')
G=nx.Graph()
for i,p in enumerate(pts[:300]):
    G.add_node(i,pos=(p[0],p[1],p[2]))
for i in range(100):
    for j in range(i+1,100):
        if np.linalg.norm(pts[i]-pts[j])<10:
            G.add_edge(i,j)
print('Nodes:',G.number_of_nodes())
print('Edges:',G.number_of_edges())
