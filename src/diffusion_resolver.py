import json
import pandas as pd
import os
import zipfile

from .indexer import get_composite_tensor

class TopologicalDiffusionResolver:
    def __init__(self, data_dir: str = '.'):
        siliq_path = os.path.join(data_dir, 'index.siliq')
        if not os.path.exists(siliq_path):
            raise FileNotFoundError(f"Database {siliq_path} not found. Run indexer first.")
            
        with zipfile.ZipFile(siliq_path, 'r') as siliq_db:
            if 'state_embeddings.parquet' in siliq_db.namelist():
                with siliq_db.open('state_embeddings.parquet') as f:
                    self.state_df = pd.read_parquet(f)
            else:
                self.state_df = pd.DataFrame()
                
            if 'unified_dict_metadata.parquet' in siliq_db.namelist():
                with siliq_db.open('unified_dict_metadata.parquet') as f:
                    self.dict_df = pd.read_parquet(f)
            else:
                self.dict_df = pd.DataFrame()
                
        # Dynamically discover schema-derived tag relevance
        self.table_tags = {}
        if not self.state_df.empty and not self.dict_df.empty:
            entities = self.dict_df[self.dict_df['type'] == 'ENTITY'].to_dict('records')
            
            for table_name in self.state_df['table_name'].unique():
                table_rows = self.state_df[self.state_df['table_name'] == table_name]
                
                # Gather all cell values (lowercase, stripped) from this table's states
                cell_values = set()
                for _, row in table_rows.iterrows():
                    try:
                        data = json.loads(row['raw_data'])
                        for val in data.values():
                            if val is not None:
                                cell_values.add(str(val).lower().strip())
                    except Exception:
                        pass
                        
                # Identify which tags have matching entities in the cell values
                relevant = set()
                for ent in entities:
                    if ent['text'].strip() in cell_values:
                        relevant.add(ent['tag'])
                        
                self.table_tags[table_name] = relevant

    def resolve(self, extracted_blocks: list) -> dict:
        if self.state_df.empty:
            return None
            
        entities = [b['obj'] for b in extracted_blocks if b['obj']['type'] == 'ENTITY']
        if not entities:
            return None
            
        query_tags = {e['tag'] for e in entities}
        
        # Coverage-priority table selection:
        # Score each table based on overlap with query entity tags.
        # Break ties using smaller schema size (fewer relevant tags).
        table_scores = []
        for table_name, tags in self.table_tags.items():
            overlap = query_tags.intersection(tags)
            score = len(overlap)
            if score > 0:
                table_scores.append((score, len(tags), table_name))
                
        if not table_scores:
            return None
            
        # Sort: score descending, size ascending
        table_scores.sort(key=lambda x: (-x[0], x[1]))
        
        max_score = table_scores[0][0]
        best_tables = [x for x in table_scores if x[0] == max_score]
        
        # Evaluate tables starting with the best scoring table
        for score, size, table_name in best_tables:
            table_rows = self.state_df[self.state_df['table_name'] == table_name]
            relevant_entities = [e for e in entities if e['tag'] in self.table_tags.get(table_name, set())]
            
            if not relevant_entities:
                continue
                
            composite_query = " ".join([e['text'] for e in relevant_entities])
            q_sin, _ = get_composite_tensor(composite_query)
            
            best_row = None
            min_dist = 999999
            
            for _, row in table_rows.iterrows():
                try:
                    data = json.loads(row['raw_data'])
                except Exception:
                    continue
                    
                # Joint lexical validation: every relevant query entity must appear in the candidate row
                valid = True
                row_str_values = [str(v).lower().strip() for v in data.values() if v is not None]
                for ent in relevant_entities:
                    if not any(ent['text'] in val for val in row_str_values):
                        valid = False
                        break
                        
                if not valid:
                    continue
                    
                # Calculate L1 distance in Z256 space for the relevant entities
                dist_0 = abs(row['q_sin_0'] - q_sin[0])
                dist_1 = abs(row['q_sin_1'] - q_sin[1])
                dist_2 = abs(row['q_sin_2'] - q_sin[2])
                dist_3 = abs(row['q_sin_3'] - q_sin[3])
                dist = dist_0 + dist_1 + dist_2 + dist_3
                
                if dist < min_dist:
                    min_dist = dist
                    best_row = data
                    
            if best_row is not None:
                return best_row
                
        return None
