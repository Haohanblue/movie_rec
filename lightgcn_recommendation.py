import random
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import torch
from torch import nn, optim
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

class LightGCN(nn.Module):
    """LightGCN模型实现"""
    def __init__(self, num_users, num_items, embedding_dim=64, K=3):
        super(LightGCN, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.K = K
        
        # 用户和物品的嵌入层
        self.users_emb = nn.Embedding(num_users, embedding_dim)
        self.items_emb = nn.Embedding(num_items, embedding_dim)
        
        # 初始化嵌入权重
        nn.init.normal_(self.users_emb.weight, std=0.1)
        nn.init.normal_(self.items_emb.weight, std=0.1)
        
    def forward(self, edge_index):
        """前向传播"""
        # 构建邻接矩阵
        num_nodes = self.num_users + self.num_items
        adj = torch.zeros(num_nodes, num_nodes)
        
        # 填充邻接矩阵
        for i in range(edge_index.shape[1]):
            user_idx = edge_index[0, i]
            item_idx = edge_index[1, i] + self.num_users
            adj[user_idx, item_idx] = 1
            adj[item_idx, user_idx] = 1
            
        # 对称归一化
        degree = torch.diag(torch.sum(adj, dim=1))
        degree_inv_sqrt = torch.diag(1.0 / torch.sqrt(torch.sum(adj, dim=1) + 1e-8))
        norm_adj = torch.mm(torch.mm(degree_inv_sqrt, adj), degree_inv_sqrt)
        
        # 初始嵌入
        emb_0 = torch.cat([self.users_emb.weight, self.items_emb.weight])
        embs = [emb_0]
        
        # 多层传播
        emb_k = emb_0
        for _ in range(self.K):
            emb_k = torch.mm(norm_adj, emb_k)
            embs.append(emb_k)
            
        # 层组合
        embs = torch.stack(embs, dim=1)
        emb_final = torch.mean(embs, dim=1)
        
        # 分离用户和物品嵌入
        users_emb_final = emb_final[:self.num_users]
        items_emb_final = emb_final[self.num_users:]
        
        return users_emb_final, self.users_emb.weight, items_emb_final, self.items_emb.weight

def load_node_csv(path, index_col):
    """加载节点映射"""
    df = pd.read_csv(path, index_col=index_col)
    mapping = {index: i for i, index in enumerate(df.index.unique())}
    return mapping

def load_edge_csv(path, src_index_col, src_mapping, dst_index_col, dst_mapping, link_index_col, rating_threshold=4):
    """加载边信息"""
    df = pd.read_csv(path)
    
    src = [src_mapping[index] for index in df[src_index_col]]
    dst = [dst_mapping[index] for index in df[dst_index_col]]
    ratings = df[link_index_col].values
    
    edge_index = [[], []]
    for i in range(len(ratings)):
        if ratings[i] >= rating_threshold:
            edge_index[0].append(src[i])
            edge_index[1].append(dst[i])
            
    return torch.tensor(edge_index)

def sample_mini_batch(batch_size, edge_index):
    """随机采样小批量数据"""
    users = edge_index[0].numpy()
    items = edge_index[1].numpy()
    
    user_indices = []
    pos_item_indices = []
    neg_item_indices = []
    
    for _ in range(batch_size):
        idx = random.randint(0, len(users) - 1)
        user = users[idx]
        pos_item = items[idx]
        
        # 随机选择负样本
        neg_item = random.randint(0, max(items))
        while neg_item in items[users == user]:
            neg_item = random.randint(0, max(items))
            
        user_indices.append(user)
        pos_item_indices.append(pos_item)
        neg_item_indices.append(neg_item)
        
    return torch.tensor(user_indices), torch.tensor(pos_item_indices), torch.tensor(neg_item_indices)

def bpr_loss(users_emb_final, users_emb_0, pos_items_emb_final, pos_items_emb_0, 
             neg_items_emb_final, neg_items_emb_0, lambda_val):
    """BPR损失函数"""
    reg_loss = lambda_val * (users_emb_0.norm(2).pow(2) + 
                            pos_items_emb_0.norm(2).pow(2) + 
                            neg_items_emb_0.norm(2).pow(2))
    
    pos_scores = torch.sum(users_emb_final * pos_items_emb_final, dim=-1)
    neg_scores = torch.sum(users_emb_final * neg_items_emb_final, dim=-1)
    
    loss = -torch.mean(torch.nn.functional.softplus(pos_scores - neg_scores)) + reg_loss
    return loss

def get_user_positive_items(edge_index):
    """获取用户正样本"""
    user_pos_items = {}
    for i in range(edge_index.shape[1]):
        user = edge_index[0][i].item()
        item = edge_index[1][i].item()
        if user not in user_pos_items:
            user_pos_items[user] = []
        user_pos_items[user].append(item)
    return user_pos_items

def RecallPrecision_ATk(groundTruth, r, k):
    """计算Recall和Precision@K"""
    num_correct_pred = torch.sum(r, dim=-1)
    user_num_liked = torch.Tensor([len(groundTruth[i]) for i in range(len(groundTruth))])
    recall = torch.mean(num_correct_pred / user_num_liked)
    precision = torch.mean(num_correct_pred) / k
    return recall.item(), precision.item()

def NDCGatK_r(groundTruth, r, k):
    """计算NDCG@K"""
    assert len(r) == len(groundTruth)
    test_matrix = torch.zeros((len(r), k))
    
    for i, items in enumerate(groundTruth):
        length = min(len(items), k)
        test_matrix[i, :length] = 1
        
    max_r = test_matrix
    idcg = torch.sum(max_r * 1.0 / torch.log2(torch.arange(2, k + 2)), axis=1)
    dcg = r * (1.0 / torch.log2(torch.arange(2, k + 2)))
    dcg = torch.sum(dcg, axis=1)
    
    idcg[idcg == 0.] = 1.
    ndcg = dcg / idcg
    ndcg[torch.isnan(ndcg)] = 0.
    return torch.mean(ndcg).item()

def get_metrics(model, edge_index, k):
    """获取评价指标"""
    model.eval()
    with torch.no_grad():
        user_embedding = model.users_emb.weight
        item_embedding = model.items_emb.weight
        
        rating = torch.matmul(user_embedding, item_embedding.T)
        
        users = edge_index[0].unique()
        test_user_pos_items = get_user_positive_items(edge_index)
        
        test_user_pos_items_list = [test_user_pos_items[user.item()] for user in users]
        
        _, top_K_items = torch.topk(rating, k=k)
        
        r = []
        for user in users:
            ground_truth_items = test_user_pos_items[user.item()]
            label = [x in ground_truth_items for x in top_K_items[user]]
            r.append(label)
            
        r = torch.Tensor(np.array(r).astype('float'))
        
        recall, precision = RecallPrecision_ATk(test_user_pos_items_list, r, k)
        ndcg = NDCGatK_r(test_user_pos_items_list, r, k)
        
        return recall, precision, ndcg

def generate_synthetic_data():
    """生成合成数据用于演示"""
    print("生成合成数据集...")
    
    # 模拟用户和物品数量
    num_users = 1000
    num_items = 500
    
    # 生成用户-物品交互
    interactions = []
    for user in range(num_users):
        # 每个用户随机喜欢5-20个物品
        num_liked = random.randint(5, 20)
        items = random.sample(range(num_items), num_liked)
        for item in items:
            interactions.append([user, item])
    
    # 转换为tensor
    edge_index = torch.tensor(interactions).T
    
    return edge_index, num_users, num_items




def main():
    """主函数"""
    print("LightGCN推荐系统演示")
    print("=" * 50)
    movie_path = './ml-latest-small/movies.csv'
    rating_path = './ml-latest-small/ratings.csv'
    user_mapping = load_node_csv(rating_path, index_col='userId')
    movie_mapping = load_node_csv(movie_path, index_col='movieId')  
    edge_index = load_edge_csv(
    rating_path,
    src_index_col='userId',
    src_mapping=user_mapping,
    dst_index_col='movieId',
    dst_mapping=movie_mapping,
    link_index_col='rating',
    rating_threshold=4,
)
    # 生成合成数据
    # edge_index, num_users, num_items = generate_synthetic_data()
    num_users, num_items = len(user_mapping), len(movie_mapping)
    num_interactions = edge_index.shape[1]
    all_indices = [i for i in range(num_interactions)]  # 所有索引
    
    train_indices, test_indices = train_test_split(
        all_indices, test_size=0.2, random_state=1)  # 将数据集划分成80:10的训练集:测试集
    val_indices, test_indices = train_test_split(
        test_indices, test_size=0.5, random_state=1)  # 将测试集划分成10:10的验证集:测试集,最后的比例就是80:10:10
    
    train_edge_index = edge_index[:, train_indices]
    val_edge_index = edge_index[:, val_indices]
    test_edge_index = edge_index[:, test_indices]
    
    print(f"数据集信息: {num_users} 用户, {num_items} 物品, {edge_index.shape[1]} 交互")
    
    # 划分数据集
    num_interactions = edge_index.shape[1]
    all_indices = list(range(num_interactions))
    
    train_indices, test_indices = train_test_split(all_indices, test_size=0.2, random_state=42)
    val_indices, test_indices = train_test_split(test_indices, test_size=0.5, random_state=42)
    
    train_edge_index = edge_index[:, train_indices]
    val_edge_index = edge_index[:, val_indices]
    test_edge_index = edge_index[:, test_indices]
    
    print(f"训练集: {train_edge_index.shape[1]} 交互")
    print(f"验证集: {val_edge_index.shape[1]} 交互")
    print(f"测试集: {test_edge_index.shape[1]} 交互")
    
    # 训练参数
    ITERATIONS = 1000
    BATCH_SIZE = 512
    LR = 1e-3
    ITERS_PER_EVAL = 100
    K = 10
    LAMBDA = 1e-6
    
    # 初始化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    model = LightGCN(num_users, num_items, embedding_dim=64, K=3)
    model = model.to(device)
    model.train()
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 数据移到设备
    train_edge_index = train_edge_index.to(device)
    val_edge_index = val_edge_index.to(device)
    test_edge_index = test_edge_index.to(device)
    
    # 训练循环
    train_losses = []
    val_losses = []
    val_recalls = []
    val_precisions = []
    val_ndcgs = []
    
    print("\n开始训练...")
    for iter in range(ITERATIONS):
        # 前向传播
        users_emb_final, users_emb_0, items_emb_final, items_emb_0 = model(train_edge_index)
        
        # 小批量采样
        user_indices, pos_item_indices, neg_item_indices = sample_mini_batch(
            BATCH_SIZE, train_edge_index)
        
        user_indices = user_indices.to(device)
        pos_item_indices = pos_item_indices.to(device)
        neg_item_indices = neg_item_indices.to(device)
        
        # 获取嵌入
        users_emb_final_batch = users_emb_final[user_indices]
        users_emb_0_batch = users_emb_0[user_indices]
        pos_items_emb_final = items_emb_final[pos_item_indices]
        pos_items_emb_0 = items_emb_0[pos_item_indices]
        neg_items_emb_final = items_emb_final[neg_item_indices]
        neg_items_emb_0 = items_emb_0[neg_item_indices]
        
        # 计算损失
        train_loss = bpr_loss(
            users_emb_final_batch, users_emb_0_batch,
            pos_items_emb_final, pos_items_emb_0,
            neg_items_emb_final, neg_items_emb_0,
            LAMBDA
        )
        
        # 反向传播
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
        
        # 评估
        if iter % ITERS_PER_EVAL == 0:
            model.eval()
            with torch.no_grad():
                val_recall, val_precision, val_ndcg = get_metrics(model, val_edge_index, K)
                
                # 计算验证损失
                users_emb_final, users_emb_0, items_emb_final, items_emb_0 = model(val_edge_index)
                user_indices, pos_item_indices, neg_item_indices = sample_mini_batch(
                    BATCH_SIZE, val_edge_index)
                
                val_loss = bpr_loss(
                    users_emb_final[user_indices], users_emb_0[user_indices],
                    items_emb_final[pos_item_indices], items_emb_0[pos_item_indices],
                    items_emb_final[neg_item_indices], items_emb_0[neg_item_indices],
                    LAMBDA
                )
                
                print(f"[迭代 {iter}/{ITERATIONS}] "
                      f"训练损失: {train_loss.item():.4f}, "
                      f"验证损失: {val_loss.item():.4f}, "
                      f"Recall@{K}: {val_recall:.4f}, "
                      f"Precision@{K}: {val_precision:.4f}, "
                      f"NDCG@{K}: {val_ndcg:.4f}")
                
                train_losses.append(train_loss.item())
                val_losses.append(val_loss.item())
                val_recalls.append(val_recall)
                val_precisions.append(val_precision)
                val_ndcgs.append(val_ndcg)
            
            model.train()
    
    # 最终测试评估
    model.eval()
    test_recall, test_precision, test_ndcg = get_metrics(model, test_edge_index, K)
    
    print("\n" + "=" * 50)
    print("最终测试结果:")
    print(f"测试Recall@{K}: {test_recall:.4f}")
    print(f"测试Precision@{K}: {test_precision:.4f}")
    print(f"测试NDCG@{K}: {test_ndcg:.4f}")
    
    # 绘制训练曲线
    plt.figure(figsize=(15, 5))
    
    # 损失曲线
    plt.subplot(1, 3, 1)
    iters = [i * ITERS_PER_EVAL for i in range(len(train_losses))]
    plt.plot(iters, train_losses, label='训练损失')
    plt.plot(iters, val_losses, label='验证损失')
    plt.xlabel('迭代次数')
    plt.ylabel('损失')
    plt.title('训练与验证损失')
    plt.legend()
    
    # Recall曲线
    plt.subplot(1, 3, 2)
    plt.plot(iters, val_recalls, label='验证Recall', color='green')
    plt.xlabel('迭代次数')
    plt.ylabel('Recall')
    plt.title('验证Recall@K')
    plt.legend()
    
    # Precision和NDCG曲线
    plt.subplot(1, 3, 3)
    plt.plot(iters, val_precisions, label='验证Precision', color='orange')
    plt.plot(iters, val_ndcgs, label='验证NDCG', color='red')
    plt.xlabel('迭代次数')
    plt.ylabel('指标值')
    plt.title('验证Precision和NDCG@K')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    print("\n训练曲线已保存为 'training_curves.png'")

if __name__ == "__main__":
    main()