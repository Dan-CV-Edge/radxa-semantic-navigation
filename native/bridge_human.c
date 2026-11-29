#include <vip_lite.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
static double prof[8];
static double seconds(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
void npu_profile(double *out){memcpy(out,prof,sizeof(prof));}

typedef struct {vip_network net; vip_buffer buf[3]; vip_buffer_create_params_t p[3]; unsigned elems[3]; float lut[2][256]; unsigned char *staging[2]; int initialized, prepared;} Context;
static char error[256];
const char *npu_error(void){return error;}
void npu_close(void *ptr){Context *c=ptr; if(!c)return; if(c->prepared)vip_finish_network(c->net); if(c->net)vip_destroy_network(c->net); for(int i=0;i<3;i++)if(c->buf[i])vip_destroy_buffer(c->buf[i]); for(int i=0;i<2;i++)free(c->staging[i]);if(c->initialized)vip_destroy(); free(c);}
#define CHECK(call) do {int s=(call); if(s!=VIP_SUCCESS){snprintf(error,sizeof(error),"%s: status %d",#call,s);goto fail;}}while(0)
void *npu_open(const char *path){
 Context *c=calloc(1,sizeof(*c)); if(!c){strcpy(error,"allocation failed");return NULL;}
 CHECK(vip_init()); c->initialized=1;
 CHECK(vip_create_network((void*)path,0,VIP_CREATE_NETWORK_FROM_FILE,&c->net));
 vip_uint32_t ni=0,no=0;
 CHECK(vip_query_network(c->net,VIP_NETWORK_PROP_INPUT_COUNT,&ni));
 CHECK(vip_query_network(c->net,VIP_NETWORK_PROP_OUTPUT_COUNT,&no));
 if(ni!=1||no!=2){strcpy(error,"Expected one input and two outputs");goto fail;}
 for(int i=0;i<3;i++){
  vip_buffer_create_params_t *p=&c->p[i]; p->memory_type=VIP_BUFFER_MEMORY_TYPE_DEFAULT;
#define QUERY(prop,dst) do {if(i==0){CHECK(vip_query_input(c->net,0,prop,dst));}else{CHECK(vip_query_output(c->net,i-1,prop,dst));}}while(0)
  QUERY(VIP_BUFFER_PROP_DATA_FORMAT,&p->data_format);
  QUERY(VIP_BUFFER_PROP_NUM_OF_DIMENSION,&p->num_of_dims);
  QUERY(VIP_BUFFER_PROP_SIZES_OF_DIMENSION,p->sizes);
  QUERY(VIP_BUFFER_PROP_QUANT_FORMAT,&p->quant_format);
  if(p->data_format!=VIP_BUFFER_FORMAT_UINT8||p->quant_format!=VIP_BUFFER_QUANTIZE_TF_ASYMM){strcpy(error,"This bridge supports UINT8 affine NBG only");goto fail;}
  QUERY(VIP_BUFFER_PROP_TF_SCALE,&p->quant_data.affine.scale);
  QUERY(VIP_BUFFER_PROP_TF_ZERO_POINT,&p->quant_data.affine.zeroPoint);
  c->elems[i]=1;for(unsigned j=0;j<p->num_of_dims;j++)c->elems[i]*=p->sizes[j];
  if(c->elems[i]!=(i==0?3*640*640:(i==1?4:1)*8400)){strcpy(error,"Unexpected tensor shape/order");goto fail;}
  if(i==0 && (p->quant_data.affine.zeroPoint!=0 || p->quant_data.affine.scale<0.003920f || p->quant_data.affine.scale>0.003923f)){strcpy(error,"Unexpected input quantization");goto fail;}
  CHECK(vip_create_buffer(p,sizeof(*p),&c->buf[i]));
  if(i!=0){ c->staging[i-1]=malloc(c->elems[i]);if(!c->staging[i-1]){strcpy(error,"Staging allocation failed");goto fail;}
   for(int j=0;j<256;j++)c->lut[i-1][j]=(j-p->quant_data.affine.zeroPoint)*p->quant_data.affine.scale;
  }
 }
 CHECK(vip_prepare_network(c->net));c->prepared=1;
 CHECK(vip_set_input(c->net,0,c->buf[0]));
 CHECK(vip_set_output(c->net,0,c->buf[1]));
 CHECK(vip_set_output(c->net,1,c->buf[2]));
 return c;
fail:npu_close(c);return NULL;
}
int npu_run(void *ptr,const unsigned char *input,float *boxes,float *scores){
 double begin=seconds(),stage;Context *c=ptr; if(!c)return -1;
 void *data=vip_map_buffer(c->buf[0]);if(!data){strcpy(error,"Input map failed");return -1;}
 memcpy(data,input,c->elems[0]);vip_unmap_buffer(c->buf[0]);
 CHECK(vip_flush_buffer(c->buf[0],VIP_BUFFER_OPER_TYPE_FLUSH));
 prof[0]=(seconds()-begin)*1000;stage=seconds();CHECK(vip_run_network(c->net));prof[1]=(seconds()-stage)*1000;stage=seconds();
 for(int k=4;k<8;k++)prof[k]=0;
 for(int i=1;i<3;i++){
  double part=seconds();
  CHECK(vip_flush_buffer(c->buf[i],VIP_BUFFER_OPER_TYPE_INVALIDATE));prof[4]+=(seconds()-part)*1000;part=seconds();
  unsigned char *raw=vip_map_buffer(c->buf[i]);if(!raw){strcpy(error,"Output map failed");goto fail;}
  memcpy(c->staging[i-1],raw,c->elems[i]);vip_unmap_buffer(c->buf[i]);raw=c->staging[i-1];prof[5]+=(seconds()-part)*1000;part=seconds();float *out=i==1?boxes:scores;for(unsigned j=0;j<c->elems[i];j++)out[j]=c->lut[i-1][raw[j]];
  prof[6]+=(seconds()-part)*1000;part=seconds();prof[7]+=(seconds()-part)*1000;
 }
 prof[2]=(seconds()-stage)*1000;prof[3]=(seconds()-begin)*1000;return 0;
fail:return -1;
}

void npu_metadata(void *ptr,float *scale,int *zero,unsigned *shape){Context*c=ptr;for(int i=0;i<3;i++){scale[i]=c->p[i].quant_data.affine.scale;zero[i]=c->p[i].quant_data.affine.zeroPoint;shape[i*5]=c->p[i].num_of_dims;for(int j=0;j<4;j++)shape[i*5+1+j]=c->p[i].sizes[j];}}
