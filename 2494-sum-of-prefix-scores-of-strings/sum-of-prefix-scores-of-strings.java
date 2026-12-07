class Solution {
    static class Node{
        Node[]children;
        int count;
        Node(){
            children=new Node[26];
            count=0;
        }
    }
    public void insert(String word,Node root){
        Node curr=root;
        for(int i=0;i<word.length();i++){
            int idx=word.charAt(i)-'a';
            if(curr.children[idx]==null){
                curr.children[idx]=new Node();
            }
            curr=curr.children[idx];
            curr.count++;
        }
    }
    public int search(Node root,String word){
        Node curr=root;
        int sum=0;
        for(int i=0;i<word.length();i++){
            int idx=word.charAt(i)-'a';
            if(curr.children[idx]==null){
                return 0;
            }
            curr=curr.children[idx];
            sum+=curr.count;
        }
        return sum;
    }
    public int[] sumPrefixScores(String[] words) {
        Node root=new Node();
        int []ans=new int[words.length];
        for(int i=0;i<words.length;i++){
            insert(words[i],root);
        }
        for(int i=0;i<words.length;i++){
            ans[i]=search(root,words[i]);
        }

        return ans;
    }
}










