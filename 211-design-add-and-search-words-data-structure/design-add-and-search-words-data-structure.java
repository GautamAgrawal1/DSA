class WordDictionary {
    static class Node{
        Node []children;
        boolean eow;
        Node(){
            children=new Node[26];
            eow=false;
        }
    }
    public Node root;
    public WordDictionary() {
        root=new Node();
    }
    public void addWord(String word) {
        Node curr=root;
        for(int i=0;i<word.length();i++){
            int idx=word.charAt(i)-'a';
            if(curr.children[idx]==null){
                curr.children[idx]=new Node();
            }
            curr=curr.children[idx];
        }
        curr.eow=true;
    }
    
    public boolean search(String word) {
        return helper(root,0,word);
    }
    public boolean helper(Node curr,int idx,String word){
        if(idx==word.length()){
            return curr.eow;
        }
        char ch=word.charAt(idx);
        if(ch=='.'){
            for(int i=0;i<26;i++){
                if(curr.children[i]!=null){
                    if(helper(curr.children[i],idx+1,word)){
                        return true;
                    }
                }
            }
            return false;
        }

        if(curr.children[ch-'a']==null){
            return false;
        }

        return helper(curr.children[ch-'a'],idx+1,word);
    }
}
















/**
 * Your WordDictionary object will be instantiated and called as such:
 * WordDictionary obj = new WordDictionary();
 * obj.addWord(word);
 * boolean param_2 = obj.search(word);
 */