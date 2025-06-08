import pandas as pd 


def dataset_gen_dis(drug_tar, tar_seq, drug_smile, tar_dis, mesh_dag, dr_ind):


    merged_column = mesh_dag[['dagN0', 'dagN1', 'dagN2', 'dagN3','dagN4', 'dagN5', 'dagN6', 'dagN7', 'dagN8', 'dagN9', 'dagN10', 'dagN11']].apply(lambda x: ', '.join(x.dropna()), axis=1)
    mesh_dag['mesh_merged'] = merged_column
    columns_to_drop = [2,3,4,5,6,7,8,9,10,11,12,13]
    mesh_dag.drop(mesh_dag.columns[columns_to_drop], axis=1, inplace=True)

    dr_tar_dis = pd.merge(drug_tar, tar_dis, on='UniProt_ID', how='left')
    dr_tar_dis.drop(['Drug_Name', 'score', 'allCui2023AA', 'diseaseName2023AA', 'mesh_heading'], axis=1, inplace=True)
    dr_tar_dis.drop_duplicates(inplace=True)



    dr_tar_dis_smiles = pd.merge(dr_tar_dis, drug_smile, left_on='Drug_ID', right_on='drugId', how='left')
    dr_tar_dis_smiles.drop(['drugId', 'drugName'], axis=1, inplace=True)
    dr_tar_dis_smiles.drop_duplicates(inplace=True)

    dr_tar_dis_seq = pd.merge(dr_tar_dis_smiles, tar_seq, left_on='UniProt_ID', right_on='uniprot_id', how='left')
    dr_tar_dis_seq.drop(['uniprot_id', 'name', 'UniProt_ID'], axis=1, inplace=True)
    dr_tar_dis_seq.drop_duplicates(inplace=True)

    dr_tar_dis_mesh = pd.merge(dr_tar_dis_seq, mesh_dag, left_on='mesh_id', right_on='meshUid', how='left')
    dr_tar_dis_mesh.drop(['meshHeading', 'meshUid'], axis=1, inplace=True)
    dr_tar_dis_mesh.drop_duplicates(inplace=True)
    dr_tar_dis_mesh.dropna(inplace=True)


    dr_tar_dis_mesh['mesh'] = dr_tar_dis_mesh['mesh_merged'].apply(lambda x: x.split(','))
    meshStr = dr_tar_dis_mesh.explode('mesh')
    meshStr.drop('mesh_merged', axis=1, inplace=True)
    meshStr['mesh'] = meshStr['mesh'].map(lambda x: x.strip() if isinstance(x, str) else x)
    meshStr.dropna(inplace=True)
    meshStr.drop_duplicates(inplace=True)

    filtered_str = pd.merge(meshStr, dr_ind, on=['Drug_ID', 'mesh_id'])
    filtered_str.drop(['Drug_ID', 'mesh_id'], axis=1, inplace=True)
    filtered_str.dropna(inplace=True)
    filtered_str.drop_duplicates(inplace=True)
    return filtered_str


def texter_dis (filtered_str):
    filtered_str['text'] = "<|startoftext|>"+ "<D>" + filtered_str['mesh'] + '<P>' + filtered_str['sequence'] + '<L>' + filtered_str['smiles'] + "<|endoftext|>"
    tex = filtered_str['text'].tolist()
    return tex