function [DistSqu,Weight] = LinearReconstruct(DistSqu,Weight,NNnnumber,reconnumber)
warning off
%% 先将给定的矩阵固定，以便于我们后面的重构
num_pt=size(DistSqu,1);
DistSquR=DistSqu.*Weight;
Weight_Fixed=Weight;%Fixed意味着固定，我们对每个点的重构都是要从其初始已知的距离信息开始的，这是因为extension后得到的距离信息可能会有不小的误差，会影响到我们的重构
DistSqu_Fixed=DistSquR;
%% 先找每个点附近能够得到最大的完整距离矩阵的下标数量
index=zeros(num_pt,NNnnumber);%记录能够知道最大完整子矩阵的位置
num_real=zeros(num_pt,1);%记录每个点能够知道完整子矩阵的时候要的下标数量
for i=1:num_pt
    if mod(i,100)==0
        fprintf('prepare %d .\n',i);
    end
    real=NNnnumber;
    Distsqu_choose=DistSqu(:,i);%来帮助我们找离xi最近的点
    while 1%找最大的得到完整子矩阵需要的点的数量以及对应的下标
        [~,I]=mink(Distsqu_choose,real);
        for j=1:real
            index(i,j)=I(j);%先记录离xi最近的real个点的下标
        end
        index_test=zeros(real,1);
        for j=1:real
            index_test(j)=index(i,j);
        end
        if sum(sum(Weight(index_test,index_test)))==real*real%如果能够得到完整的子矩阵
            num_real(i)=real;%记录下此时最近的数量
            break%结束迭代
        else%如果得到的不是完整的
            for j=1:real
                index(i,j)=0;%重置index
            end
            real=real-1;%那就考虑更小的子矩阵
        end
    end
end
%% 判断有哪些点可以进行重构
temp=max(num_real);
index(:,temp+1:end)=[];
max_rank=0;
for i=1:num_pt%先来找最大的rank是多少
    index_test=zeros(num_real(i),1);
    for j=1:num_real(i)
        index_test(j)=index(i,j);
    end
    temp=rank(DistSquR(index_test,index_test),1e-6);
    if temp>max_rank
        max_rank=temp;
    end
end
for i=1:num_pt%把小于最大rank的都去掉不要重构
    index_test=zeros(num_real(i),1);
    for j=1:num_real(i)
        index_test(j)=index(i,j);
    end
    temp=rank(DistSquR(index_test,index_test),1e-6);
    if temp<max_rank
        num_real(i)=1;
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 开始重构
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% 准备阶段
for i=1:num_pt
    if mod(i,100)==0
        fprintf('Extend %d .\n',i);
    end
    if num_real(i)==1
        continue
    end
    index_op=zeros(num_real(i),1);%记录可以用来操作重构的距离，相当于是保真组
    realsize=num_real(i);
    for j=1:realsize
        index_op(j)=index(i,j);%记录可用矩阵对应的这些下标
    end
    waiting=1:num_pt;
    for j=1:realsize
        waiting(index_op(j))=0;
    end
    waiting(waiting==0)=[];%用来标记哪些下标对应的点的距离还没重构
    %constant=realsize-1;
    Weight_1=Weight_Fixed;
    DistSquR_1=DistSqu_Fixed;
    iterate=1;%统计我们一共扩张了几次
    flag=0;%终止循环的标准
    %% 
    while 1
        A=Weight_1(index_op,:);%方便我们观测其他点和保真项中点的已知距离
        A_count=sum(A);%统计每个还没扩张的点与保真项中的点重合的距离数目
        count=0;
        j=1;%等下统计的标记
        doing=0;%统计这次就要操作的点
         recon_index=zeros(max_rank,1);%统计这次有哪些点算指标
        %% 看看xi附近多少个点符合扩张的条件
        while 1%向要准备扩张的集合里加点
            if A_count(waiting(j))>=max_rank%如果重合的点比最大的秩要大，我们就看这些重合的点里能不能组合出一个满秩的，但是这个组合的方式我们是要记住的
                %temp_sum=A_count(waiting(j));%暂时存储一下waitingj这个点有距离信息已知的点的总数
                temp_l=1;
                temp_index=0;
                for k=1:numel(index_op)
                    if Weight_1(index_op(k),waiting(j))==1
                        temp_index(temp_l)=index_op(k);
                        temp_l=temp_l+1;
                    end
                end
                temp_rank=rank(DistSquR_1(temp_index,temp_index));
                if temp_rank<max_rank%不符合秩的要求就跳过这个点
                    j=j+1;
                    continue
                end
                temp_b=nchoosek(temp_index,max_rank);
                %flag=0;
                for k=1:numel(temp_b(:,1))%找无关组
                    if rank(DistSquR_1(temp_b(k,:),temp_b(k,:)),1e-6)==max_rank
                        %flag=1;
                        count=count+1;%计数器增加一个
                        recon_index(:,count)=temp_b(k,:);%找到后记录这个无关组的数据
                        doing(count)=waiting(j);%说明这个点能够重构，加进来
                        waiting(j)=0;%这个点可以去掉了，这是准备去掉的标记
                        break
                    end
                end
            end
            j=j+1;
            if j>numel(waiting)
                break
            end
        end
        %% 开始扩张
        if count==0%如果当前点没有能扩张的点了
            break
        end
        waiting(waiting==0)=[];%将标记的点从waiting中全部去掉
        DoSize=numel(doing);
        indexSize=numel(index_op);
        coefficients=zeros(max_rank,DoSize);%用来记录系数
        for j=1:DoSize
            temp_A=DistSquR_1(recon_index(:,j),recon_index(:,j));
            temp_b=DistSquR_1(recon_index(:,j),doing(j));
            coefficients(:,j)=temp_A\temp_b;
        end
        for j=1:DoSize
            for k=1:indexSize
                if Weight_1(index_op(k),doing(j))==0%根据前面得到的系数，重建距离
                    DistSquR_1(index_op(k),doing(j))=DistSquR_1(index_op(k),recon_index(:,j))*coefficients(:,j);
                    Weight_1(index_op(k),doing(j))=1;
                    Weight_1(doing(j),index_op(k))=Weight_1(index_op(k),doing(j));
                    DistSquR_1(doing(j),index_op(k))=DistSquR_1(index_op(k),doing(j));
                    if isnan(DistSquR_1(index_op(k),doing(j)))
                        continue
                    end
                    DistSquR(index_op(k),doing(j))=DistSquR_1(index_op(k),doing(j));
                    Weight(index_op(k),doing(j))=1;
                    Weight(doing(j),index_op(k))=Weight(index_op(k),doing(j));
                    DistSquR(doing(j),index_op(k))=DistSquR(index_op(k),doing(j));
                end
            end
        end
        for j=1:DoSize
            for k=1:DoSize
                if Weight_1(doing(j),doing(k))==0
                    DistSquR_1(doing(j),doing(k))=DistSquR_1(doing(j),recon_index(:,k))*coefficients(:,k);
                    Weight_1(doing(j),doing(k))=1;
                    Weight_1(doing(k),doing(j))=Weight_1(doing(j),doing(k));
                    DistSquR_1(doing(k),doing(j))=DistSquR_1(doing(j),doing(k));
                    if isnan(DistSquR_1(doing(j),doing(k)))
                        continue
                    end
                    DistSquR(doing(j),doing(k))=DistSquR_1(doing(j),doing(k));
                    Weight(doing(j),doing(k))=1;
                    Weight(doing(k),doing(j))=Weight(doing(j),doing(k));
                    DistSquR(doing(k),doing(j))=DistSquR(doing(j),doing(k));
                end
            end
        end
        count=indexSize+1;
        for j=1:DoSize
            index_op(count)=doing(j);
            count=count+1;
        end
        iterate=iterate+1;
        %constant=constant+1;
        %if iterate>1
        %    break
        %end
        if numel(index_op)>reconnumber%这个标识是我们每个点重建到已知多少点
            break
        end
    end
end
DistSqu(Weight==1)=DistSquR(Weight==1);
end



                       