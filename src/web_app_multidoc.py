from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import sys
import json
import uuid
from pathlib import Path
import threading
import traceback

from reason_tree_kb_multidoc import ReasonTreeKB

sys.path.insert(0, str(Path(__file__).parent.parent))

app = Flask(__name__, 
    template_folder=os.path.join(Path(__file__).parent.parent, 'templates'),
    static_folder=os.path.join(Path(__file__).parent.parent, 'static')
)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'uploads'

kb = ReasonTreeKB()
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)

processing_tasks = {}

@app.route('/')
def index():
    return render_template('index_multidoc.html')

@app.route('/api/documents')
def get_documents():
    try:
        documents = []
        for doc_id, info in kb.documents.items():
            documents.append({
                'doc_id': doc_id,
                'doc_name': info['doc_name'],
                'node_count': info['node_count'],
                'added_time': info['added_time'],
                'total_pages': info.get('total_pages', '?'),
                'has_full_text': info.get('has_full_text', False)
            })
        return jsonify({'success': True, 'documents': documents})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': '没有文件'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': '文件名为空'})
        
        if not file.filename.endswith('.pdf'):
            return jsonify({'success': False, 'error': '只支持PDF文件'})
        
        task_id = str(uuid.uuid4())[:8]
        temp_path = Path(app.config['UPLOAD_FOLDER']) / f"{task_id}_{file.filename}"
        file.save(temp_path)
        
        thread = threading.Thread(
            target=process_document,
            args=(task_id, str(temp_path), file.filename)
        )
        thread.start()
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '文件已上传，正在处理...'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/task/<task_id>')
def get_task_status(task_id):
    if task_id in processing_tasks:
        return jsonify(processing_tasks[task_id])
    return jsonify({'success': False, 'error': '任务不存在'})

@app.route('/api/query', methods=['POST'])
def query_document():
    try:
        data = request.json
        user_query = data.get('query', '')
        use_cache = data.get('use_cache', True)
        
        if not user_query:
            return jsonify({'success': False, 'error': '查询不能为空'})
        
        result = kb.query(user_query, use_cache=use_cache)
        trajectory = getattr(kb, 'last_trajectory', {})
        
        return jsonify({
            'success': True,
            'answer': result,
            'trajectory': trajectory
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/document/<doc_id>')
def get_document_detail(doc_id):
    """获取文档详情（增强版，包含full_text预览）"""
    try:
        tree = kb.get_tree(doc_id)
        if not tree:
            return jsonify({'success': False, 'error': '文档不存在'})
        
        nodes_info = []
        for node in tree['structure']:
            nodes_info.append({
                'title': node['title'],
                'node_id': node['node_id'],
                'start_index': node['start_index'],
                'end_index': node['end_index'],
                'summary': node['summary'],
                'has_full_text': bool(node.get('full_text', '')),
                'text_length': node.get('full_text_stats', {}).get('char_count', 0),
                'page_count': node.get('full_text_stats', {}).get('page_count', 0),
                'full_text_preview': node.get('full_text', '')[:500] + '...' if node.get('full_text') else ''
            })
        
        return jsonify({
            'success': True,
            'document': {
                'doc_id': doc_id,
                'doc_name': tree['doc_name'],
                'doc_description': tree['doc_description'],
                'total_pages': tree.get('total_pages', 0),
                'structure': nodes_info
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/document/<doc_id>/full_text/<node_id>')
def get_node_full_text(doc_id, node_id):
    """获取节点的完整文本"""
    try:
        full_text = kb.get_node_full_text(doc_id, node_id)
        if full_text:
            return jsonify({'success': True, 'full_text': full_text})
        else:
            return jsonify({'success': False, 'error': '完整文本不存在'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/delete/<doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    try:
        kb.delete_document(doc_id)
        return jsonify({'success': True, 'message': '删除成功'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/cache/clear', methods=['POST'])
def clear_cache():
    try:
        kb.clear_cache()
        return jsonify({'success': True, 'message': '缓存已清除'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/stats')
def get_stats():
    try:
        stats = kb.get_vector_stats()
        return jsonify({'success': True, 'stats': stats})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def process_document(task_id, temp_path, original_filename):
    try:
        processing_tasks[task_id] = {
            'status': 'processing',
            'progress': 0,
            'message': '开始处理...'
        }
        
        processing_tasks[task_id]['progress'] = 30
        processing_tasks[task_id]['message'] = '正在分析文档...'
        
        doc_id = kb.add_document(temp_path)
        
        if doc_id:
            processing_tasks[task_id] = {
                'status': 'completed',
                'progress': 100,
                'message': '处理完成',
                'doc_id': doc_id,
                'doc_name': Path(temp_path).stem
            }
        else:
            processing_tasks[task_id] = {
                'status': 'failed',
                'progress': 0,
                'message': '处理失败'
            }
        
        try:
            os.remove(temp_path)
        except:
            pass
            
    except Exception as e:
        processing_tasks[task_id] = {
            'status': 'failed',
            'progress': 0,
            'message': f'处理失败: {str(e)}'
        }

if __name__ == '__main__':
    print("="*60)
    print("智能知识库管理系统 - 多文档联合检索版")
    print("="*60)
    print("模型配置：")
    print(f"  🧠 LLM: Qwen3-2B")
    print(f"  🔢 Embedding: Qwen3-Embedding-0.6B")
    print(f"  📊 Reranker: Qwen3-Reranker-0.6B")
    print("="*60)
    print("检索流程：")
    print("  1. 跨文档向量检索 → Top-30候选")
    print("  2. Reranker全局精排 → Top-8最相关")
    print("  3. 智能上下文压缩（动态Token分配）")
    print("  4. LLM生成最终答案")
    print("="*60)
    print(f"访问地址: http://localhost:5000")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)