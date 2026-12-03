# Preparación de BDD100K para Mask R-CNN

## Paquete correcto

Mask R-CNN necesita las anotaciones de **segmentación por instancias** de BDD100K 10K:
`bdd100k_ins_seg_labels_trainval.zip` (MD5 oficial esperado: `651b41f229d7327d8c4af97772de4390`).

No utilizar `bdd100k_seg_maps.zip` ni `bdd100k_sem_seg_labels_trainval.zip`: contienen etiquetas semánticas, no identidades de objetos individuales.

El paquete de instancias contiene bitmasks RGBA para train y val:
`bdd100k/labels/ins_seg/bitmasks/{train,val}`, además de colormaps, polígonos y RLEs. Las imágenes correspondientes son las 10K imágenes BDD100K, no el paquete 100K.

## Descarga y comprobación

El workflow `.github/workflows/maskrcnn-instance-data.yml` prueba fuentes alternativas, descarga el primer ZIP válido, comprueba la firma ZIP y el MD5 oficial, extrae y valida las máscaras. Los archivos grandes no se guardan en Git.

Fuentes probadas por orden:
1. ETH/BDD100K: `https://dl.cv.ethz.ch/bdd100k/data/bdd100k_ins_seg_labels_trainval.zip`
2. Mirror IP que se utilizó para otros paquetes BDD100K: `http://128.32.162.150/bdd100k/bdd100k_ins_seg_labels_trainval.zip`
3. Mirror S3: `https://bdd-data-storage-release.s3.us-west-2.amazonaws.com/bdd100k/2021/bdd100k_ins_seg_labels_trainval.zip`

La fuente solo se considera válida si el MD5 coincide. El workflow conserva el ZIP, las máscaras y los JSON COCO como artefactos de Actions. También admite la vía acordada de Google Drive API: configura los secretos `GDRIVE_SERVICE_ACCOUNT_JSON` (JSON completo de la cuenta de servicio) y `GDRIVE_FILE_ID` (ID del ZIP compartido). Comparte el ZIP en Drive con el correo `client_email` de esa cuenta de servicio como lector. El runner lee el archivo directamente desde Drive, sin pasar por el teléfono o el ordenador local, y valida su MD5 antes de aceptarlo.

## Conversión para Mask R-CNN

BDD100K codifica cada máscara de instancia en RGBA: R = categoría (0 es fondo; las categorías válidas son 1–8), G = atributos, y el ID de instancia de 16 bits se reconstruye como (B << 8) + A. Los bits de G codifican truncado (bit 3), oclusión (bit 2), crowd (bit 1) e ignore (bit 0). El decodificador debe conservar ambos bytes; usar solo B fusiona instancias con IDs distintos. La documentación oficial especifica que solo se evalúan las primeras ocho categorías de instancia.

Se usa el conversor oficial BDD100K para producir:
- `ins_seg_train_coco.json`
- `ins_seg_val_coco.json`

El comando oficial para bitmasks es `python -m bdd100k.label.to_coco -m ins_seg --only-mask -i <directorio_bitmasks> -o <json_coco>`.

## Limitación importante

El workflow prepara y convierte los datos; no entrena Mask R-CNN. Antes del entrenamiento se debe comprobar que los nombres de imagen del COCO JSON coinciden con los JPG del paquete `bdd100k_images_10k.zip` ya disponible y crear el Dataset/DataLoader de torchvision con máscaras binarias por instancia y etiquetas de clase. No se debe mezclar con las 19 clases semánticas de DeepLabV3+: Mask R-CNN usa las 8 categorías de instancia de BDD100K.


## Modelo oficial preentrenado (inferencia, sin entrenamiento)

El repositorio oficial SysCV publica Mask R-CNN R-50-FPN 3x para las ocho clases BDD100K:
- Configuración: https://github.com/SysCV/bdd100k-models/blob/main/ins_seg/configs/ins_seg/mask_rcnn_r50_fpn_3x_ins_seg_bdd100k.py
- Checkpoint: https://dl.cv.ethz.ch/bdd100k/ins_seg/models/mask_rcnn_r50_fpn_3x_ins_seg_bdd100k.pth
- MD5 publicado: https://dl.cv.ethz.ch/bdd100k/ins_seg/models/mask_rcnn_r50_fpn_3x_ins_seg_bdd100k.md5

La configuración pertenece a MMDetection 2.x; los pesos no son intercambiables directamente con el modelo Torchvision de `train_maskrcnn_bdd100k.py`. La prueba separada `.github/workflows/maskrcnn-official-inference.yml` intenta recuperar checkpoint/configuración y ejecutar inferencia de muestra, sin entrenar ni modificar el workflow de entrenamiento. El flujo es manual para no consumir minutos de Actions en cada commit.

El decodificador común `scripts/decode_bdd100k_instance_mask.py` implementa la codificación oficial y tiene una prueba sintética con IDs superiores a 255.
