class WordFilter {
    static class Node{
        Node []children;
        List<Integer>list;
        Node(){
            children=new Node[26];
            list=new ArrayList<>();
        }
    }
    static Node root1;
    static Node root2;
    public WordFilter(String[] words) {
        root1=new Node();
        root2=new Node();

        for(int i=0;i<words.length;i++){
            insert(root1,words[i],i,false);
            insert(root2,words[i],i,true);
        }
    }
    public void insert(Node root,String words,int index,boolean reversecheck){
        Node curr=root;
        curr.list.add(index);
        for(int i=0;i<words.length();i++){
            int check=reversecheck?words.length()-1-i:i;
            int idx=words.charAt(check)-'a';

            if(curr.children[idx]==null){
                curr.children[idx]=new Node();
            }
            curr=curr.children[idx];
            curr.list.add(index);
        }
    }
    public List<Integer> search(Node root,String word,boolean reversecheck){
        Node curr=root;
        for(int i=0;i<word.length();i++){
            int check=reversecheck?word.length()-1-i:i;
            int idx=word.charAt(check)-'a';
            if(curr.children[idx]==null){
                return Collections.emptyList();
            }
            curr=curr.children[idx];
        }
        return curr.list;
    }
    public int f(String pref, String suff) {
        List<Integer>prefix=search(root1,pref,false);
        List<Integer>suffix=search(root2,suff,true);
        int i=prefix.size()-1;
        int j=suffix.size()-1;
        while(i>=0 && j>=0){
            if(prefix.get(i).equals(suffix.get(j))){
                return prefix.get(i);
            }
            if(prefix.get(i)>suffix.get(j)){
                i--;
            } else{
                j--;
            }
        }
        return -1;
    }
}

/**
 * Your WordFilter object will be instantiated and called as such:
 * WordFilter obj = new WordFilter(words);
 * int param_1 = obj.f(pref,suff);
 */









