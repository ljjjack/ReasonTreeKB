import os
import json
import uuid
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Set
import PyPDF2
import re

# 尝试导入深度学习库
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ Transformers未安装: {e}")
    TRANSFORMERS_AVAILABLE = False

# 尝试导入向量检索库
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    VECTOR_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ 向量检索库未安装: {e}")
    VECTOR_AVAILABLE = False

# ====================== 配置 ======================
# 本地模型路径配置
LLM_MODEL_PATH = r"C:\models\Qwen\Qwen3___5-2B"
EMBEDDING_MODEL_PATH = r"C:\models\Qwen\Qwen3-Embedding-0___6B"
RERANKER_MODEL_PATH = r"C:\models\Qwen\Qwen3-Reranker-0___6B"

WORKSPACE = "kb_workspace"
USE_GPU = False
MAX_CONTEXT_TOKENS = 2000
MAX_NODE_PAGES = 5
ENABLE_TEXT_CACHE = True
VECTOR_INDEX_DIR = "vector_index"

# 多文档检索配置
VECTOR_RECALL_TOP_K = 30  # 向量检索召回数量
RERANKER_TOP_K = 8        # Reranker精排后保留数量
RERANKER_BATCH_SIZE = 8
RERANKER_MIN_SCORE = 0.3

# 智能压缩配置
HIGH_IMPORTANCE_THRESHOLD = 0.7   # 高重要性阈值（保留完整文本）
MEDIUM_IMPORTANCE_THRESHOLD = 0.4 # 中重要性阈值（保留关键段落）
MAX_FULL_TEXT_NODES = 3           # 最多保留完整文本的节点数
MAX_KEY_PARAGRAPHS = 3            # 中重要性节点最多保留段落数

# ====================== 模型管理 ======================
class ModelManager:
    """模型管理器 - 支持LLM、Embedding、Reranker"""
    _instance = None
    _pipe = None
    _model_loaded = False
    _embedder = None
    _reranker = None
    _reranker_tokenizer = None
    _use_local_embedder = True
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def load_model(self):
        """加载本地大语言模型"""
        if self._model_loaded and self._pipe is not None:
            return self._pipe
        
        if not TRANSFORMERS_AVAILABLE:
            print("⚠️ Transformers不可用，使用降级模式")
            return None
        
        print("正在加载本地大语言模型...")
        print(f"模型路径: {LLM_MODEL_PATH}")
        
        try:
            if not os.path.exists(LLM_MODEL_PATH):
                raise FileNotFoundError(f"模型路径不存在: {LLM_MODEL_PATH}")
            
            if USE_GPU and torch.cuda.is_available():
                device = "cuda"
                print("使用GPU加速")
            else:
                device = "cpu"
                print("使用CPU推理")
            
            print("  - 加载tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(
                LLM_MODEL_PATH, 
                trust_remote_code=True,
                local_files_only=True
            )
            
            print("  - 加载模型...")
            model = AutoModelForCausalLM.from_pretrained(
                LLM_MODEL_PATH,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                local_files_only=True
            )
            
            model = model.to(device)
            
            print("  - 创建pipeline...")
            self._pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device=0 if device == "cuda" else -1,
                max_new_tokens=500,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
            
            self._model_loaded = True
            print("✅ 本地大语言模型加载成功！")
            return self._pipe
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            self._model_loaded = False
            return None
    
    def load_embedder(self):
        """加载本地Embedding模型"""
        if self._embedder is not None:
            return self._embedder
        
        global VECTOR_AVAILABLE
        
        if not VECTOR_AVAILABLE:
            print("⚠️ 向量检索库未安装")
            return None
        
        print("正在加载本地Embedding模型...")
        print(f"模型路径: {EMBEDDING_MODEL_PATH}")
        
        try:
            if not os.path.exists(EMBEDDING_MODEL_PATH):
                raise FileNotFoundError(f"Embedding模型路径不存在: {EMBEDDING_MODEL_PATH}")
            
            self._embedder = SentenceTransformer(
                EMBEDDING_MODEL_PATH,
                device='cuda' if USE_GPU and torch.cuda.is_available() else 'cpu'
            )
            
            test_embedding = self._embedder.encode("测试文本", normalize_embeddings=True)
            print(f"  - 向量维度: {len(test_embedding)}")
            print(f"  - 设备: {self._embedder.device}")
            
            print("✅ 本地Embedding模型加载成功！")
            return self._embedder
            
        except Exception as e:
            print(f"❌ 本地Embedding模型加载失败: {e}")
            VECTOR_AVAILABLE = False
            return None
    
    def load_reranker(self):
        """加载Reranker模型"""
        if self._reranker is not None:
            return self._reranker, self._reranker_tokenizer
        
        if not TRANSFORMERS_AVAILABLE:
            print("⚠️ Transformers不可用，无法加载Reranker")
            return None, None
        
        print("正在加载本地Reranker模型...")
        print(f"模型路径: {RERANKER_MODEL_PATH}")
        
        try:
            if not os.path.exists(RERANKER_MODEL_PATH):
                raise FileNotFoundError(f"Reranker模型路径不存在: {RERANKER_MODEL_PATH}")
            
            if USE_GPU and torch.cuda.is_available():
                device = "cuda"
                print("使用GPU加速")
            else:
                device = "cpu"
                print("使用CPU推理")
            
            print("  - 加载tokenizer...")
            self._reranker_tokenizer = AutoTokenizer.from_pretrained(
                RERANKER_MODEL_PATH,
                trust_remote_code=True,
                local_files_only=True
            )
            
            print("  - 加载模型...")
            self._reranker = AutoModelForCausalLM.from_pretrained(
                RERANKER_MODEL_PATH,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                local_files_only=True
            )
            
            self._reranker = self._reranker.to(device)
            self._reranker.eval()
            
            print("✅ 本地Reranker模型加载成功！")
            return self._reranker, self._reranker_tokenizer
            
        except Exception as e:
            print(f"❌ Reranker模型加载失败: {e}")
            return None, None
    
    def compute_relevance_score(self, query: str, document: str) -> float:
        """计算相关性分数"""
        reranker, tokenizer = self.load_reranker()
        
        if reranker is None or tokenizer is None:
            return 0.5
        
        try:
            prompt = f"查询: {query}\n文档: {document[:512]}"
            
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )
            
            if USE_GPU and torch.cuda.is_available():
                inputs = {k: v.to('cuda') for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = reranker(**inputs)
                if hasattr(outputs, 'logits'):
                    score = torch.sigmoid(outputs.logits[0, 0]).item()
                else:
                    hidden_states = outputs.last_hidden_state
                    score = torch.mean(hidden_states).item()
                    score = 1 / (1 + np.exp(-score))
            
            return min(max(score, 0.0), 1.0)
            
        except Exception as e:
            print(f"Reranker计算失败: {e}")
            return 0.5
    
    def batch_rerank(self, query: str, candidates: List[Dict], text_key: str = 'text') -> List[Dict]:
        """批量重排序"""
        if not candidates:
            return []
        
        reranker, tokenizer = self.load_reranker()
        
        if reranker is None or tokenizer is None:
            return candidates
        
        print(f"    Reranking {len(candidates)} 个候选节点...")
        
        try:
            scores = []
            for doc in candidates:
                doc_text = doc.get(text_key, '')
                if not doc_text:
                    doc_text = doc.get('summary', doc.get('title', ''))
                score = self.compute_relevance_score(query, doc_text[:512])
                scores.append(score)
            
            for i, doc in enumerate(candidates):
                doc['rerank_score'] = scores[i]
            
            reranked = sorted(candidates, key=lambda x: x.get('rerank_score', 0), reverse=True)
            filtered = [doc for doc in reranked if doc.get('rerank_score', 0) >= RERANKER_MIN_SCORE]
            
            print(f"    Reranking完成，平均分数: {np.mean(scores):.3f}")
            return filtered
            
        except Exception as e:
            print(f"批量Rerank失败: {e}")
            return candidates
    
    def llm_call(self, prompt: str, max_tokens: int = 500, use_fallback: bool = True) -> str:
        """调用大语言模型"""
        pipe = self.load_model() if TRANSFORMERS_AVAILABLE else None
        
        if pipe is None:
            if use_fallback:
                return self._smart_fallback(prompt)
            return ""
        
        try:
            messages = [{"role": "user", "content": prompt}]
            result = pipe(
                messages, 
                return_full_text=False, 
                max_new_tokens=max_tokens,
                do_sample=False
            )
            return result[0]["generated_text"].strip()
        except Exception as e:
            print(f"LLM调用失败: {e}")
            if use_fallback:
                return self._smart_fallback(prompt)
            return ""
    
    def _smart_fallback(self, prompt: str) -> str:
        """智能降级响应"""
        return "文档分析完成。您可以通过提问来获取文档中的信息。"

model_manager = ModelManager()

def llm_call(prompt: str, max_tokens: int = 500) -> str:
    return model_manager.llm_call(prompt, max_tokens)

def get_embedding(text: str) -> Optional[np.ndarray]:
    """获取文本向量"""
    embedder = model_manager.load_embedder()
    if embedder is None:
        return None
    try:
        if len(text) > 8192:
            text = text[:8192]
        embedding = embedder.encode(text, normalize_embeddings=True)
        return embedding.astype('float32')
    except Exception as e:
        print(f"向量化失败: {e}")
        return None

def rerank_results(query: str, candidates: List[Dict], text_key: str = 'text') -> List[Dict]:
    """重排序结果"""
    return model_manager.batch_rerank(query, candidates, text_key)

# ====================== 向量索引管理 ======================
class VectorIndexManager:
    """向量索引管理器"""
    
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.index_dir = workspace / VECTOR_INDEX_DIR
        self.index_dir.mkdir(exist_ok=True)
        
        self.node_index_file = self.index_dir / "node_index.faiss"
        self.node_metadata_file = self.index_dir / "node_metadata.json"
        
        self.node_index = None
        self.node_metadata = []
        
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """加载向量索引"""
        global VECTOR_AVAILABLE
        
        if not VECTOR_AVAILABLE:
            return
        
        if self.node_index_file.exists() and self.node_metadata_file.exists():
            try:
                self.node_index = faiss.read_index(str(self.node_index_file))
                with open(self.node_metadata_file, 'r', encoding='utf-8') as f:
                    self.node_metadata = json.load(f)
                print(f"✅ 加载节点索引: {self.node_index.ntotal} 个节点")
            except Exception as e:
                print(f"加载节点索引失败: {e}")
                self.node_index = None
                self.node_metadata = []
        else:
            self.node_index = None
            self.node_metadata = []
    
    def build_indexes(self, documents: Dict):
        """构建向量索引"""
        global VECTOR_AVAILABLE
        
        if not VECTOR_AVAILABLE:
            print("❌ 向量检索不可用，跳过索引构建")
            return
        
        print("正在构建向量索引（使用Qwen3-Embedding模型）...")
        embedder = model_manager.load_embedder()
        if embedder is None:
            print("❌ Embedding模型不可用")
            return
        
        node_embeddings = []
        node_metadata_list = []
        
        total_nodes = sum(info['node_count'] for info in documents.values())
        print(f"  节点总数: {total_nodes}")
        
        node_count = 0
        
        for doc_id, info in documents.items():
            tree_file = Path(info['tree_file'])
            if tree_file.exists():
                try:
                    with open(tree_file, 'r', encoding='utf-8') as f:
                        tree = json.load(f)
                    
                    for node in tree.get('structure', []):
                        node_text = f"{node['title']}\n{node['summary']}"
                        full_text = node.get('full_text', '')
                        if full_text:
                            node_text += f"\n{full_text[:1000]}"
                        
                        node_emb = get_embedding(node_text)
                        if node_emb is not None:
                            node_embeddings.append(node_emb)
                            node_metadata_list.append({
                                'doc_id': doc_id,
                                'doc_name': info['doc_name'],
                                'node_id': node['node_id'],
                                'title': node['title'],
                                'summary': node['summary'],
                                'full_text': node.get('full_text', ''),
                                'start_index': node['start_index'],
                                'end_index': node['end_index'],
                                'has_full_text': bool(node.get('full_text', ''))
                            })
                            node_count += 1
                except Exception as e:
                    print(f"    处理文档 {doc_id} 时出错: {e}")
            
            if node_count % 50 == 0:
                print(f"    已处理 {node_count}/{total_nodes} 个节点")
        
        if node_embeddings:
            node_emb_array = np.array(node_embeddings)
            dimension = node_emb_array.shape[1]
            self.node_index = faiss.IndexFlatIP(dimension)
            self.node_index.add(node_emb_array)
            faiss.write_index(self.node_index, str(self.node_index_file))
            with open(self.node_metadata_file, 'w', encoding='utf-8') as f:
                json.dump(node_metadata_list, f, ensure_ascii=False, indent=2)
            print(f"✅ 节点索引构建完成: {len(node_embeddings)} 个节点, 维度: {dimension}")
        else:
            print("⚠️ 没有节点向量可构建索引")
    
    def search_nodes(self, query: str, top_k: int = VECTOR_RECALL_TOP_K) -> List[Dict]:
        """跨文档向量检索"""
        global VECTOR_AVAILABLE
        
        if not VECTOR_AVAILABLE or self.node_index is None:
            return []
        
        query_emb = get_embedding(query)
        if query_emb is None:
            return []
        
        query_emb = query_emb.reshape(1, -1)
        scores, indices = self.node_index.search(query_emb, top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0 and idx < len(self.node_metadata):
                results.append({
                    **self.node_metadata[idx],
                    'vector_score': float(score)
                })
        
        return results

# ====================== 文本提取与处理 ======================
class TextExtractor:
    """文本提取器"""
    
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.cache_dir = workspace / "text_cache"
        if ENABLE_TEXT_CACHE:
            self.cache_dir.mkdir(exist_ok=True)
    
    def extract_full_text(self, pdf_path: str, start_page: int, end_page: int, 
                         node_id: str = None, doc_id: str = None) -> Dict:
        """提取节点完整文本"""
        
        if ENABLE_TEXT_CACHE and doc_id and node_id:
            cache_key = f"{doc_id}_{node_id}"
            cached = self._get_cached_text(cache_key)
            if cached:
                return cached
        
        result = self._extract_from_pdf(pdf_path, start_page, end_page)
        
        if ENABLE_TEXT_CACHE and doc_id and node_id and result['success']:
            self._save_cached_text(f"{doc_id}_{node_id}", result)
        
        return result
    
    def _extract_from_pdf(self, pdf_path: str, start_page: int, end_page: int) -> Dict:
        """从PDF提取文本"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_path)
            total_pages = len(pdf_reader.pages)
            
            end_page = min(end_page, start_page + MAX_NODE_PAGES - 1, total_pages)
            
            extracted_pages = []
            full_text = ""
            
            for page_num in range(start_page - 1, end_page):
                if page_num < total_pages:
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    if page_text:
                        page_text = self._clean_text(page_text)
                        extracted_pages.append({
                            'page_num': page_num + 1,
                            'text': page_text
                        })
                        full_text += page_text + "\n\n"
            
            if not full_text:
                return {'success': False, 'error': '无法提取文本'}
            
            enhanced = self._enhance_text(full_text, extracted_pages)
            
            return {
                'success': True,
                'full_text': full_text,
                'pages': extracted_pages,
                'enhanced': enhanced,
                'stats': {
                    'char_count': len(full_text),
                    'page_count': len(extracted_pages),
                    'start_page': start_page,
                    'end_page': end_page
                }
            }
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _clean_text(self, text: str) -> str:
        """清洗文本"""
        text = re.sub(r'\n\s*\n', '\n\n', text)
        lines = text.split('\n')
        if len(lines) > 2:
            lines = [l for l in lines if not re.match(r'^\s*\d+\s*$', l)]
        text = '\n'.join(lines)
        return text.strip()
    
    def _enhance_text(self, full_text: str, pages: List[Dict]) -> Dict:
        """增强文本"""
        sentences = re.split(r'[。！？；]', full_text)
        key_sentences = [s.strip() for s in sentences if len(s.strip()) > 20][:10]
        
        marked_text = full_text
        for page in pages:
            marker = f"\n[第{page['page_num']}页开始]\n"
            marked_text = marked_text.replace(page['text'], marker + page['text'])
        
        return {
            'marked_text': marked_text,
            'key_sentences': key_sentences,
            'sentence_count': len(sentences),
            'paragraphs': full_text.split('\n\n')[:20]
        }
    
    def _get_cached_text(self, cache_key: str) -> Optional[Dict]:
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return None
    
    def _save_cached_text(self, cache_key: str, data: Dict):
        cache_file = self.cache_dir / f"{cache_key}.json"
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"缓存保存失败: {e}")
    
    def extract_key_paragraphs(self, full_text: str, query: str, max_paragraphs: int = 3) -> List[str]:
        """提取关键段落"""
        paragraphs = full_text.split('\n\n')
        if not paragraphs:
            return []
        
        query_words = set(query.lower().split())
        scored_paragraphs = []
        
        for para in paragraphs:
            if len(para) < 20:
                continue
            para_lower = para.lower()
            keyword_score = sum(2 for word in query_words if word in para_lower)
            length_score = len(para) / 1000
            score = keyword_score + length_score
            
            if score > 0:
                scored_paragraphs.append((score, para))
        
        scored_paragraphs.sort(key=lambda x: x[0], reverse=True)
        return [para for score, para in scored_paragraphs[:max_paragraphs]]

# ====================== 文档树构建 ======================
def extract_pdf_text(pdf_path: str, pages_limit: int = 20) -> Tuple[str, int]:
    """提取PDF文本"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        total_pages = len(pdf_reader.pages)
        pages_to_read = min(pages_limit, total_pages)
        
        text = ""
        for i in range(pages_to_read):
            try:
                page = pdf_reader.pages[i]
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            except Exception as e:
                continue
        
        if not text:
            raise ValueError("无法提取任何文本内容")
        
        return text, total_pages
    except Exception as e:
        print(f"PDF读取失败: {e}")
        return "", 0

def build_tree_from_pdf(pdf_path: str, text_extractor: TextExtractor) -> Dict:
    """构建文档树结构"""
    print(f"正在分析文档: {Path(pdf_path).name}")
    
    pdf_text, total_pages = extract_pdf_text(pdf_path, pages_limit=20)
    if not pdf_text:
        raise ValueError("无法提取PDF文本内容")
    
    print(f"  总页数: {total_pages}")
    
    print("  📝 生成文档描述...")
    doc_description = llm_call(f"用一句话总结这个文档（30字以内）：{pdf_text[:1000]}", max_tokens=100)
    
    if not doc_description or len(doc_description) < 5:
        doc_description = f"关于{Path(pdf_path).stem}的技术文档"
    
    print("  📚 提取文档结构...")
    num_sections = min(5, max(2, total_pages // 10 + 1))
    
    structure_prompt = f"""分析文档，提取{num_sections}个主要章节。返回JSON数组。

文档内容：
{pdf_text[:2000]}

返回格式（只返回JSON）：
[{{"title": "章节名", "summary": "一句话总结", "estimated_pages": "X-Y"}}]"""
    
    try:
        structure_json = llm_call(structure_prompt, max_tokens=600)
        structure_json = structure_json.strip()
        if structure_json.startswith('```'):
            structure_json = structure_json.split('```')[1]
            if structure_json.startswith('json'):
                structure_json = structure_json[4:]
        structure_json = structure_json.strip()
        nodes = json.loads(structure_json)
        
        structure = []
        pages_per_section = total_pages // max(1, len(nodes))
        
        for i, node in enumerate(nodes):
            start_page = i * pages_per_section + 1
            end_page = min((i + 1) * pages_per_section, total_pages)
            
            full_text_data = text_extractor.extract_full_text(
                pdf_path, start_page, end_page, 
                node_id=f"{i+1:04d}", doc_id="temp"
            )
            
            structure.append({
                "title": node.get("title", f"第{i+1}部分"),
                "node_id": f"{i+1:04d}",
                "start_index": start_page,
                "end_index": end_page,
                "summary": node.get("summary", f"第{i+1}部分内容"),
                "full_text": full_text_data.get('full_text', '') if full_text_data.get('success') else '',
                "full_text_stats": full_text_data.get('stats', {}) if full_text_data.get('success') else {},
                "key_sentences": full_text_data.get('enhanced', {}).get('key_sentences', []) if full_text_data.get('success') else []
            })
        
    except Exception as e:
        print(f"  ⚠️ 使用默认结构: {e}")
        structure = []
        num_sections = min(5, max(2, total_pages // 5 + 1))
        pages_per_section = total_pages // num_sections
        
        for i in range(num_sections):
            start_page = i * pages_per_section + 1
            end_page = min((i + 1) * pages_per_section, total_pages)
            
            full_text_data = text_extractor.extract_full_text(
                pdf_path, start_page, end_page,
                node_id=f"{i+1:04d}", doc_id="temp"
            )
            
            structure.append({
                "title": f"第{i+1}部分",
                "node_id": f"{i+1:04d}",
                "start_index": start_page,
                "end_index": end_page,
                "summary": f"第{i+1}部分内容",
                "full_text": full_text_data.get('full_text', '') if full_text_data.get('success') else '',
                "full_text_stats": full_text_data.get('stats', {}) if full_text_data.get('success') else {},
                "key_sentences": full_text_data.get('enhanced', {}).get('key_sentences', []) if full_text_data.get('success') else []
            })
    
    return {
        "doc_name": Path(pdf_path).stem,
        "doc_description": doc_description,
        "total_pages": total_pages,
        "structure": structure
    }

# ====================== 知识库类 ======================
class ReasonTreeKB:
    def __init__(self):
        self.workspace = Path(WORKSPACE)
        self.workspace.mkdir(exist_ok=True)
        self.meta_file = self.workspace / "kb_meta.json"
        self.query_cache_file = self.workspace / "query_cache.json"
        self.documents = self._load_meta()
        self.query_cache = self._load_query_cache()
        self.text_extractor = TextExtractor(self.workspace)
        
        self.vector_manager = VectorIndexManager(self.workspace) if VECTOR_AVAILABLE else None
        
        if self.documents and VECTOR_AVAILABLE and self.vector_manager:
            print("检测到现有文档，重建向量索引...")
            try:
                self.vector_manager.build_indexes(self.documents)
            except Exception as e:
                print(f"向量索引构建失败: {e}")
        
        self.last_trajectory = {}
        self.reranker_available = TRANSFORMERS_AVAILABLE and os.path.exists(RERANKER_MODEL_PATH)

    def _load_meta(self) -> Dict:
        if self.meta_file.exists():
            try:
                with open(self.meta_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except:
                return {}
        return {}

    def _save_meta(self):
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, indent=2, ensure_ascii=False)

    def _load_query_cache(self) -> Dict:
        if self.query_cache_file.exists():
            try:
                with open(self.query_cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except:
                return {}
        return {}

    def _save_query_cache(self):
        if len(self.query_cache) > 100:
            items = list(self.query_cache.items())
            self.query_cache = dict(items[-100:])
        
        with open(self.query_cache_file, "w", encoding="utf-8") as f:
            json.dump(self.query_cache, f, indent=2, ensure_ascii=False)

    def add_document(self, file_path: str) -> Optional[str]:
        """添加文档"""
        file_path = Path(file_path)
        if not file_path.exists():
            print(f"文件不存在: {file_path}")
            return None
        
        doc_id = str(uuid.uuid4())[:8]
        print(f"添加文档: {file_path.name} (ID: {doc_id})")
        
        try:
            result = build_tree_from_pdf(str(file_path), self.text_extractor)
            
            for node in result['structure']:
                node['doc_id'] = doc_id
            
            tree_file = self.workspace / f"{doc_id}.json"
            with open(tree_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            self.documents[doc_id] = {
                "doc_id": doc_id,
                "doc_name": result["doc_name"],
                "file_path": str(file_path),
                "added_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "node_count": len(result["structure"]),
                "tree_file": str(tree_file),
                "total_pages": result["total_pages"],
                "doc_description": result["doc_description"],
                "has_full_text": all(node.get('full_text', '') for node in result['structure'])
            }
            self._save_meta()
            
            if VECTOR_AVAILABLE and self.vector_manager:
                print("  重建向量索引...")
                self.vector_manager.build_indexes(self.documents)
            
            print(f"✅ 添加成功！节点数: {len(result['structure'])}")
            return doc_id
            
        except Exception as e:
            print(f"❌ 添加失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_tree(self, doc_id: str) -> Optional[Dict]:
        if doc_id not in self.documents:
            return None
        try:
            with open(self.documents[doc_id]["tree_file"], "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return None

    def delete_document(self, doc_id: str):
        if doc_id in self.documents:
            tree_file = Path(self.documents[doc_id]["tree_file"])
            if tree_file.exists():
                tree_file.unlink()
            
            for cache_file in self.text_extractor.cache_dir.glob(f"{doc_id}_*.json"):
                cache_file.unlink()
            
            del self.documents[doc_id]
            self._save_meta()
            
            if VECTOR_AVAILABLE and self.vector_manager:
                print("  重建向量索引...")
                self.vector_manager.build_indexes(self.documents)
            
            print(f"✅ 删除成功: {doc_id}")
            return True
        return False

    def _cross_document_retrieve(self, user_query: str) -> Tuple[List[Dict], List[Dict]]:
        """跨文档检索：向量召回 + Reranker精排"""
        
        # 阶段1: 向量检索跨文档召回
        print(f"  🔍 跨文档向量检索（召回{VECTOR_RECALL_TOP_K}个候选）...")
        vector_candidates = self.vector_manager.search_nodes(user_query, top_k=VECTOR_RECALL_TOP_K) if self.vector_manager else []
        
        if not vector_candidates:
            print("    向量检索无结果")
            return [], []
        
        print(f"    召回 {len(vector_candidates)} 个节点，来自 {len(set(n['doc_id'] for n in vector_candidates))} 个文档")
        
        # 显示召回统计
        doc_stats = {}
        for node in vector_candidates[:10]:
            doc_name = node['doc_name']
            doc_stats[doc_name] = doc_stats.get(doc_name, 0) + 1
            print(f"      - [{node['doc_name']}] {node['title']} (向量分: {node['vector_score']:.3f})")
        
        # 阶段2: Reranker全局精排
        print(f"  🎯 Reranker全局精排（保留{RERANKER_TOP_K}个最相关）...")
        
        if self.reranker_available:
            # 准备重排序数据
            rerank_candidates = []
            for node in vector_candidates:
                text = f"{node['title']}\n{node['summary']}"
                full_text = node.get('full_text', '')
                if full_text:
                    text += f"\n{full_text[:500]}"
                
                rerank_candidates.append({
                    **node,
                    'text': text
                })
            
            # 执行重排序
            reranked = rerank_results(user_query, rerank_candidates, text_key='text')
            
            print(f"    精排完成，保留 {len(reranked)} 个节点")
            for i, node in enumerate(reranked[:RERANKER_TOP_K], 1):
                print(f"      {i}. [{node['doc_name']}] {node['title']} (最终分: {node.get('rerank_score', node.get('vector_score', 0)):.3f})")
            
            return vector_candidates, reranked
        else:
            # 降级：使用向量分数排序
            vector_candidates.sort(key=lambda x: x.get('vector_score', 0), reverse=True)
            reranked = vector_candidates[:RERANKER_TOP_K]
            print(f"    Reranker不可用，使用向量分数排序")
            return vector_candidates, reranked

    def _smart_context_compress(self, nodes: List[Dict], user_query: str, max_tokens: int = MAX_CONTEXT_TOKENS) -> Tuple[str, List[Dict]]:
        """智能上下文压缩 - 根据重要性动态分配Token"""
        
        if not nodes:
            return "", []
        
        print(f"  📦 智能压缩上下文（目标Token: {max_tokens}）...")
        
        # 获取每个节点的重要性分数
        for node in nodes:
            score = node.get('rerank_score', node.get('vector_score', 0.5))
            node['importance'] = score
        
        # 按重要性排序
        nodes_sorted = sorted(nodes, key=lambda x: x.get('importance', 0), reverse=True)
        
        compressed_nodes = []
        current_tokens = 0
        full_text_count = 0
        
        for node in nodes_sorted:
            importance = node.get('importance', 0.5)
            
            # 根据重要性决定压缩级别
            if importance >= HIGH_IMPORTANCE_THRESHOLD and full_text_count < MAX_FULL_TEXT_NODES:
                # 高重要性：保留完整文本
                compression_level = 'full'
                full_text_count += 1
            elif importance >= MEDIUM_IMPORTANCE_THRESHOLD:
                # 中重要性：保留关键段落
                compression_level = 'key_paragraphs'
            else:
                # 低重要性：只保留摘要
                compression_level = 'summary_only'
            
            # 构建节点内容
            node_context = self._build_node_context(node, user_query, compression_level)
            estimated_tokens = len(node_context) // 2
            
            if current_tokens + estimated_tokens > max_tokens:
                # 超出限制，尝试进一步压缩
                if compression_level == 'full':
                    # 降级为关键段落
                    node_context = self._build_node_context(node, user_query, 'key_paragraphs')
                    estimated_tokens = len(node_context) // 2
                    
                    if current_tokens + estimated_tokens <= max_tokens:
                        current_tokens += estimated_tokens
                        compressed_nodes.append({
                            **node,
                            'compression': 'key_paragraphs',
                            'context': node_context
                        })
                    elif compression_level == 'key_paragraphs':
                        # 降级为摘要
                        node_context = self._build_node_context(node, user_query, 'summary_only')
                        estimated_tokens = len(node_context) // 2
                        
                        if current_tokens + estimated_tokens <= max_tokens:
                            current_tokens += estimated_tokens
                            compressed_nodes.append({
                                **node,
                                'compression': 'summary_only',
                                'context': node_context
                            })
                    # 如果还不行，跳过该节点
                elif compression_level == 'key_paragraphs':
                    node_context = self._build_node_context(node, user_query, 'summary_only')
                    estimated_tokens = len(node_context) // 2
                    
                    if current_tokens + estimated_tokens <= max_tokens:
                        current_tokens += estimated_tokens
                        compressed_nodes.append({
                            **node,
                            'compression': 'summary_only',
                            'context': node_context
                        })
                # 摘要也无法加入，跳过
            else:
                current_tokens += estimated_tokens
                compressed_nodes.append({
                    **node,
                    'compression': compression_level,
                    'context': node_context
                })
        
        # 构建最终上下文
        context_parts = []
        for node in compressed_nodes:
            context_parts.append(node['context'])
        
        final_context = '\n'.join(context_parts)
        
        print(f"    压缩完成: {len(compressed_nodes)}/{len(nodes)} 个节点, {current_tokens}/{max_tokens} tokens")
        for node in compressed_nodes:
            print(f"      - [{node['compression']}] {node['title']} (重要性: {node['importance']:.3f})")
        
        return final_context, compressed_nodes
    
    def _build_node_context(self, node: Dict, query: str, compression_level: str) -> str:
        """根据压缩级别构建节点上下文"""
        
        doc_name = node.get('doc_name', '未知文档')
        title = node.get('title', '未知章节')
        start_page = node.get('start_index', '?')
        end_page = node.get('end_index', '?')
        summary = node.get('summary', '')
        full_text = node.get('full_text', '')
        importance = node.get('importance', 0.5)
        
        header = f"\n{'='*50}\n"
        header += f"【{title}】（来自《{doc_name}》第{start_page}-{end_page}页）\n"
        header += f"摘要：{summary}\n"
        
        if compression_level == 'full':
            # 完整文本
            content = f"完整内容：\n{full_text[:1500]}\n"
            if len(full_text) > 1500:
                content += f"...（内容较长，共{len(full_text)}字符）\n"
                
        elif compression_level == 'key_paragraphs':
            # 关键段落
            key_paragraphs = self.text_extractor.extract_key_paragraphs(full_text, query, max_paragraphs=MAX_KEY_PARAGRAPHS)
            if key_paragraphs:
                content = "关键段落：\n"
                for para in key_paragraphs:
                    content += f"\n  {para}\n"
            else:
                content = f"相关内容：{full_text[:300]}...\n"
                
        else:  # summary_only
            # 只保留摘要
            content = ""
        
        # 添加重要性标记
        if importance >= 0.7:
            relevance_mark = "⭐⭐⭐ 高度相关"
        elif importance >= 0.4:
            relevance_mark = "⭐⭐ 中度相关"
        else:
            relevance_mark = "⭐ 轻度相关"
        
        return header + f"相关度：{relevance_mark}\n" + content + "\n"

    def query(self, user_query: str, use_cache: bool = True) -> str:
        """多文档联合检索查询"""
        print(f"\n用户问题: {user_query}")
        
        if not self.documents:
            return "知识库为空，请先添加文档。"
        
        # 检查缓存
        cache_key = hashlib.md5(user_query.encode()).hexdigest()
        if use_cache and cache_key in self.query_cache:
            print("  💾 使用缓存结果")
            cached = self.query_cache[cache_key]
            self.last_trajectory = cached.get('trajectory', {})
            return cached.get('answer', '')
        
        # ========== 阶段1: 跨文档检索 ==========
        print("\n" + "="*50)
        print("阶段1: 跨文档联合检索")
        print("="*50)
        
        vector_candidates, reranked_nodes = self._cross_document_retrieve(user_query)
        
        if not reranked_nodes:
            return "未找到相关内容，请尝试其他问题或添加更多文档。"
        
        # ========== 阶段2: 智能上下文压缩 ==========
        print("\n" + "="*50)
        print("阶段2: 智能上下文压缩")
        print("="*50)
        
        context, compressed_nodes = self._smart_context_compress(reranked_nodes, user_query, MAX_CONTEXT_TOKENS)
        
        # ========== 阶段3: 生成答案 ==========
        print("\n" + "="*50)
        print("阶段3: 生成最终答案")
        print("="*50)
        
        prompt = f"""基于以下从多个文档中检索到的内容回答问题。

{context}

问题：{user_query}

要求：
1. 答案要准确、具体，基于提供的文档内容
2. 引用具体的文档名称和章节名
3. 如果信息来自多个文档，请整合回答
4. 语言简洁明了，条理清晰

答案："""
        
        answer = llm_call(prompt, max_tokens=600)
        
        if not answer or len(answer) < 20:
            answer = self._build_fallback_answer(compressed_nodes, user_query)
        
        # 记录检索轨迹
        self.last_trajectory = {
            'query': user_query,
            'retrieval_method': 'cross_document_reranker' if self.reranker_available else 'cross_document_vector',
            'embedding_model': 'Qwen3-Embedding-0.6B' if VECTOR_AVAILABLE else 'None',
            'reranker_model': 'Qwen3-Reranker-0.6B' if self.reranker_available else 'None',
            'recalled_count': len(vector_candidates),
            'recalled_docs': list(set(n['doc_name'] for n in vector_candidates[:10])),
            'final_nodes': [
                {
                    'doc_name': node.get('doc_name'),
                    'title': node.get('title'),
                    'importance': node.get('importance', 0),
                    'compression': node.get('compression', 'unknown'),
                    'vector_score': node.get('vector_score', 0),
                    'rerank_score': node.get('rerank_score', 0)
                }
                for node in compressed_nodes
            ],
            'context_tokens': len(context) // 2,
            'context_length': len(context)
        }
        
        # 保存缓存
        if use_cache:
            self.query_cache[cache_key] = {
                'answer': answer,
                'trajectory': self.last_trajectory,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            self._save_query_cache()
        
        return answer
    
    def _build_fallback_answer(self, nodes: List[Dict], query: str) -> str:
        """构建降级答案"""
        answer = f"🔍 关于「{query}」的相关内容：\n\n"
        
        for i, node in enumerate(nodes[:5], 1):
            doc_name = node.get('doc_name', '未知文档')
            title = node.get('title', '未知章节')
            start_page = node.get('start_index', '?')
            end_page = node.get('end_index', '?')
            summary = node.get('summary', '')
            
            answer += f"{i}. 【{title}】（《{doc_name}》第{start_page}-{end_page}页）\n"
            answer += f"   {summary}\n\n"
        
        return answer

    def list_documents(self):
        if not self.documents:
            print("知识库为空")
            return []
        
        doc_list = []
        for doc_id, info in self.documents.items():
            doc_list.append({
                'doc_id': doc_id,
                'doc_name': info['doc_name'],
                'node_count': info['node_count'],
                'added_time': info['added_time'],
                'total_pages': info.get('total_pages', '?'),
                'has_full_text': info.get('has_full_text', False)
            })
            print(f"[{doc_id}] {info['doc_name']} | 页数: {info.get('total_pages', '?')} | "
                  f"节点数: {info['node_count']} | 完整文本: {'✓' if info.get('has_full_text') else '✗'}")
        
        return doc_list
    
    def get_node_full_text(self, doc_id: str, node_id: str) -> Optional[str]:
        tree = self.get_tree(doc_id)
        if not tree:
            return None
        
        for node in tree['structure']:
            if node['node_id'] == node_id:
                return node.get('full_text', '')
        return None
    
    def get_node_by_id(self, doc_id: str, node_id: str) -> Optional[Dict]:
        tree = self.get_tree(doc_id)
        if not tree:
            return None
        
        for node in tree['structure']:
            if node['node_id'] == node_id:
                return node
        return None
    
    def clear_cache(self):
        self.query_cache = {}
        self._save_query_cache()
        
        if self.text_extractor.cache_dir.exists():
            for cache_file in self.text_extractor.cache_dir.glob("*.json"):
                cache_file.unlink()
        
        print("✅ 缓存已清除")
    
    def get_vector_stats(self) -> Dict:
        if not VECTOR_AVAILABLE or not self.vector_manager:
            return {'available': False}
        
        return {
            'available': True,
            'embedding_model': 'Qwen3-Embedding-0.6B',
            'reranker_model': 'Qwen3-Reranker-0.6B' if self.reranker_available else 'None',
            'node_index_size': self.vector_manager.node_index.ntotal if self.vector_manager.node_index else 0,
            'node_metadata_count': len(self.vector_manager.node_metadata)
        }